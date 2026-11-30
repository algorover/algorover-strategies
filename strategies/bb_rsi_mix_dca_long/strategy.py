from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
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


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _sma(values: deque[float]) -> float:
    return sum(values) / len(values)


class BbRsiMixDcaLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    mix_entry_level: PositiveFloat = 20.0
    mix_exit_level: PositiveFloat = 80.0
    drop_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 10.0
    max_legs: PositiveInt = 5
    leg_scale: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90


class BbRsiMixDcaLong(Strategy):
    """Bollinger/RSI MIX crossover long with progressive DCA legs.

    FMZ index 3379 (Bollinger-Band-and-RSI-Mixing-with-DCA-Strategy.md). Executable
    Pine: ``mix = (d + BBval)/2`` with StochRSI ``d`` and scaled BB position;
    ``crossover(mix,20)`` opens; DCA on ``crossunder(close, entry*(1-X%))`` up to
    ``A`` legs with size ``(P+X)*Z`` (``leg_scale=1.5`` vs main); exit on
    ``crossunder(mix,80)`` or avg-price TP/SL percents. Pine fixed qty replaced by
    shared managed sizing for every entry and DCA add-on. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbRsiMixDcaLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len + 2)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        stoch_len = int(config.stoch_length)
        self._rsi_samples: deque[float] = deque(maxlen=stoch_len + 2)
        self._stoch_samples: deque[float] = deque(maxlen=int(config.smooth_k) + 2)
        self._k_samples: deque[float] = deque(maxlen=int(config.smooth_d) + 2)
        self._prev_mix: float | None = None
        self._prev_close: float | None = None
        self._entry_price: float | None = None
        self._legs = 0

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
        if self._real_loss_exit(bar.close.as_double()):
            self._reset_cycle()
            return
        if self._has_pending():
            return
        state = self._advance(bar, trade=True)
        if state is None:
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            avg = self._avg_px()
            if avg is not None:
                stop = avg * (1.0 - float(self.config.stop_loss_pct) / 100.0)
                take = avg * (1.0 + float(self.config.take_profit_pct) / 100.0)
                if (
                    state["exit_mix"]
                    or _crossed_under(self._prev_close or close, stop, close, stop)
                    or _crossed_over(self._prev_close or close, take, close, take)
                ):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._reset_cycle()
                    return
        if state["entry"] and not is_long:
            self._start_cycle(close)
            self._enter(close, scale=1.0)
            return
        if is_long and state["dca"] and self._legs < int(self.config.max_legs):
            self._enter(close, scale=float(self.config.leg_scale))
            self._entry_price = close

    def _mix(self) -> float | None:
        bands = self._bands()
        if bands is None or len(self._k_samples) < int(self.config.smooth_d):
            return None
        _, _, _, basis, dev = bands
        close = self._closes[-1]
        if dev <= 0.0:
            bb_val = 50.0
        else:
            bb_val = (close - basis) / dev * 30.0 + 50.0
        d_val = _sma(self._k_samples)
        return (d_val + bb_val) / 2.0

    def _bands(self) -> tuple[float, float, float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        upper = basis + dev
        lower = basis - dev
        return upper, lower, lower, basis, dev

    def _stoch_rsi(self) -> float | None:
        length = int(self.config.stoch_length)
        if len(self._rsi_samples) < length:
            return None
        window = list(self._rsi_samples)[-length:]
        lo = min(window)
        hi = max(window)
        if hi == lo:
            return 50.0
        return (window[-1] - lo) / (hi - lo) * 100.0

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_mix = self._prev_mix
        self._closes.append(close)
        self._rsi.update_raw(close)
        if self._rsi.initialized:
            self._rsi_samples.append(self._rsi.value)
            stoch = self._stoch_rsi()
            if stoch is not None:
                self._stoch_samples.append(stoch)
                if len(self._stoch_samples) >= int(self.config.smooth_k):
                    k_val = _sma(self._stoch_samples)
                    self._k_samples.append(k_val)
        mix = self._mix()
        if mix is None or prev_mix is None or prev_close is None:
            if mix is not None:
                self._prev_mix = mix
            self._prev_close = close
            return None
        entry_mix = _crossed_over(prev_mix, float(self.config.mix_entry_level), mix, float(self.config.mix_entry_level))
        exit_mix = _crossed_under(prev_mix, float(self.config.mix_exit_level), mix, float(self.config.mix_exit_level))
        dca = False
        if self._entry_price is not None and self._legs > 0:
            trigger = self._entry_price * (1.0 - float(self.config.drop_pct) / 100.0)
            dca = _crossed_under(prev_close, trigger, close, trigger)
        self._prev_mix = mix
        self._prev_close = close
        if not trade:
            return None
        return {"entry": entry_mix, "exit_mix": exit_mix, "dca": dca}

    def _start_cycle(self, close: float) -> None:
        self._entry_price = close
        self._legs = 0

    def _reset_cycle(self) -> None:
        self._entry_price = None
        self._legs = 0

    def _avg_px(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, price: float, *, scale: float) -> None:
        qty = self._qty(price, scale=scale)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        self._legs += 1

    def _qty(self, price: float, *, scale: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                strategy_size_multiplier=float(scale),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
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
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-rsi-mix-dca-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-mix-dca-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "dca_scale": float(scale),
            },
        )
        return quantity

    def _real_loss_exit(self, close: float) -> bool:
        """Flatten after an adverse completed-bar move from the actual fill average."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        average = float(positions[0].avg_px_open)
        if self.portfolio.is_net_long(self.config.instrument_id) and close <= average * (
            1.0 - float(self.config.stop_loss_pct) / 100.0
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi.reset()
        self._rsi_samples.clear()
        self._stoch_samples.clear()
        self._k_samples.clear()
        self._prev_mix = None
        self._prev_close = None
        self._reset_cycle()
