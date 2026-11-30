from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-ema-golden-cross-tier-tp-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MultiEmaGoldenCrossTierTpLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_length: PositiveInt = 25
    ema_mid_length: PositiveInt = 50
    ema_long_length: PositiveInt = 100
    lookback_bars: PositiveInt = 20
    pip_buffer: PositiveFloat = 0.0003
    tp_multiplier_1: PositiveFloat = 1.0
    tp_multiplier_2: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 150
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiEmaGoldenCrossTierTpLong(Strategy):
    """EMA 25/50/100 golden cross with tiered take-profit long.

    FMZ index 4224 (Multi-EMA-Golden-Cross-Strategy-with-Tiered-Take-Profit.md).
    Long when EMA25>EMA50>EMA100 and ``crossover(close, ema25)``; stop at lowest low
    minus pip buffer; tier exits at 1.0x and 1.5x risk; ``crossunder(close, ema100)``
    closes legs; stop closes second leg only. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. ``pip_buffer`` applied as price ratio (forex pips → crypto).
    Managed ``order_fraction`` sizing replaces Pine 50/50 qty legs with partial closes.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The first tier is a
    reduce-only partial close sized from the actual position. After the first tier the
    port stops checking the source stop, and a restart loses the tier state, so a
    ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``) is checked on
    every completed bar low. The source stop / second tier / EMA100 cross full exit and
    the added stop cancel open orders and close reduce-only, latching until actually flat
    with nothing pending. A net position without a strategy position record, or an
    unexpected short, is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop and
    exit latch.
    """

    def __init__(self, config: MultiEmaGoldenCrossTierTpLongConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema25 = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema50 = ExponentialMovingAverage(int(config.ema_mid_length))
        self._ema100 = ExponentialMovingAverage(int(config.ema_long_length))
        self._lows: deque[float] = deque(maxlen=int(config.lookback_bars) + 1)
        self._prev_close: float | None = None
        self._prev_ema25: float | None = None
        self._prev_ema100: float | None = None
        self._stop_price = 0.0
        self._take_profit_1 = 0.0
        self._take_profit_2 = 0.0
        self._leg1_open = False
        self._entry_qty = 0.0
        self._exit_pending = False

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
        entry_sig = self._advance(bar, trade=True)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short is closed rather than held.
        risk_exit = is_short or (is_long and self._stop_hit(low))
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending():
            return

        if is_long and self._leg1_open:
            cross_ema100 = (
                self._prev_close is not None
                and self._prev_ema100 is not None
                and _crossed_under(self._prev_close, self._prev_ema100, close, float(self._ema100.value))
            )
            if low <= self._stop_price or high >= self._take_profit_2 or cross_ema100:
                # Full exit (the source also closes the first tier on this bar).
                if self._latch_exit(True):
                    return
            if high >= self._take_profit_1:
                self._partial_close(50.0)
                self._leg1_open = False

        if not is_long and entry_sig:
            lowest_low = min(self._lows) if self._lows else low
            if self._enter(OrderSide.BUY, close):
                buffer = close * float(self.config.pip_buffer)
                self._stop_price = lowest_low - buffer
                risk = close - self._stop_price
                self._take_profit_1 = close + risk * float(self.config.tp_multiplier_1)
                self._take_profit_2 = close + risk * float(self.config.tp_multiplier_2)
                self._leg1_open = True

    def _stop_hit(self, low: float) -> bool:
        position = self._strategy_position()
        if position is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _clear_exit_state(self) -> None:
        self._clear_trade_state()

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        low = bar.low.as_double()
        self._lows.append(low)
        self._ema25.update_raw(close)
        self._ema50.update_raw(close)
        self._ema100.update_raw(close)

        entry_sig = False
        if (
            trade
            and self._ema25.initialized
            and self._ema50.initialized
            and self._ema100.initialized
            and self._prev_close is not None
            and self._prev_ema25 is not None
        ):
            ema25 = float(self._ema25.value)
            ema50 = float(self._ema50.value)
            ema100 = float(self._ema100.value)
            golden = ema25 > ema50 > ema100
            cross_up = _crossed_over(self._prev_close, self._prev_ema25, close, ema25)
            entry_sig = golden and cross_up

        if self._ema25.initialized:
            self._prev_ema25 = float(self._ema25.value)
        if self._ema100.initialized:
            self._prev_ema100 = float(self._ema100.value)
        self._prev_close = close
        return entry_sig

    def _partial_close(self, qty_percent: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self._entry_qty <= 0.0 or self.instrument is None:
            return
        pos = positions[0]
        remaining = abs(float(pos.quantity))
        raw = min(self._entry_qty * qty_percent / 100.0, remaining)
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if qty is None or float(qty) <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _clear_trade_state(self) -> None:
        self._stop_price = 0.0
        self._take_profit_1 = 0.0
        self._take_profit_2 = 0.0
        self._leg1_open = False
        self._entry_qty = 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_exit_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _strategy_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self._entry_qty = float(quantity)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema25.reset()
        self._ema50.reset()
        self._ema100.reset()
        self._lows.clear()
        self._prev_close = self._prev_ema25 = self._prev_ema100 = None
        self._clear_trade_state()
        self._exit_pending = False
