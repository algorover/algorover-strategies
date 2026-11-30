from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class BbVwmaGoldenRevertLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 50
    bb_mult: PositiveFloat = 1.5
    golden_ratio: PositiveFloat = 0.618
    ema_fast: PositiveInt = 50
    ema_slow: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 250


class BbVwmaGoldenRevertLong(Strategy):
    """VWMA Bollinger golden-ratio touch long with EMA trend filter.

    FMZ index 3377 (Mean-Reversion-Trading-Strategy-Based-on-Bollinger-Bands-and-
    Golden-Ratio.md). ``basis = vwma(hlc3, 50)``; bands at ``±0.618 * 1.5 * stdev``.
    Long when ``ema50 > ema200`` and price touches lower golden band; exit on
    ``crossover(close, upper_618)`` or ``5%`` stop. Long-only. Source ``period: 1h``
    → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbVwmaGoldenRevertLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._hlc3: deque[float] = deque(maxlen=length)
        self._volumes: deque[float] = deque(maxlen=length)
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if self._has_pending():
            return
        state = self._advance(bar, trade=True)
        if state is None:
            return
        close = bar.close.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            self._refresh_stop_from_position()
            if close < self._stop_price or state["exit"]:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = 0.0
                self._stop_price = 0.0
                is_long = False
        if not is_long and state["entry"]:
            self._enter(close)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._hlc3) < length:
            return None
        hlc3_vals = list(self._hlc3)
        vols = list(self._volumes)
        vol_sum = sum(vols)
        if vol_sum <= 0.0:
            return None
        basis = sum(p * v for p, v in zip(hlc3_vals, vols, strict=True)) / vol_sum
        dev = float(self.config.bb_mult) * sqrt(
            sum((x - sum(hlc3_vals) / length) ** 2 for x in hlc3_vals) / length,
        )
        golden = float(self.config.golden_ratio) * dev
        return basis, basis + golden, basis - golden

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hlc3 = (high + low + close) / 3.0
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        self._hlc3.append(hlc3)
        self._volumes.append(volume)
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        bands = self._bands()
        if (
            bands is None
            or not self._ema_fast.initialized
            or not self._ema_slow.initialized
            or prev_close is None
            or prev_upper is None
        ):
            if bands is not None:
                _, upper, _ = bands
                self._prev_close = close
                self._prev_upper = upper
            return None
        _, upper, lower = bands
        trend_up = float(self._ema_fast.value) > float(self._ema_slow.value)
        touch = close < lower or low <= lower
        entry = trend_up and touch
        exit_sig = _crossed_over(prev_close, prev_upper, close, upper)
        self._prev_close = close
        self._prev_upper = upper
        if not trade:
            return None
        return {"entry": entry, "exit": exit_sig}

    def _enter(self, close: float) -> None:
        qty = self._qty(close)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        self._entry_price = close
        self._stop_price = close * (1.0 - float(self.config.stop_loss_pct) / 100.0)

    def _refresh_stop_from_position(self) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if positions:
            self._entry_price = float(positions[0].avg_px_open)
            self._stop_price = self._entry_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-vwma-golden-revert-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-vwma-golden-revert-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hlc3.clear()
        self._volumes.clear()
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._prev_close = None
        self._prev_upper = None
        self._entry_price = 0.0
        self._stop_price = 0.0
