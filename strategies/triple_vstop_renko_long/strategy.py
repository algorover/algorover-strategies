from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-vstop-renko-long"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _ohlc4(bar: Bar) -> float:
    return (
        bar.open.as_double()
        + bar.high.as_double()
        + bar.low.as_double()
        + bar.close.as_double()
    ) / 4.0


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Ohlc4VolatilityStop:
    """Pine v4 volatility stop using ohlc4 (FMZ 5294)."""

    def __init__(self, length: int, multiplier: float) -> None:
        self.multiplier = multiplier
        self.atr = AverageTrueRange(length, ma_type=MovingAverageType.WILDER)
        self.value: float | None = None
        self.is_uptrend: bool | None = None
        self._maximum: float | None = None
        self._minimum: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None and self.is_uptrend is not None and self.atr.initialized

    def update(self, *, high: float, low: float, close: float, ohlc4: float) -> None:
        maximum = max(self._maximum if self._maximum is not None else ohlc4, ohlc4)
        minimum = min(self._minimum if self._minimum is not None else ohlc4, ohlc4)
        self.atr.update_raw(high, low, close)
        if not self.atr.initialized:
            self._maximum = maximum
            self._minimum = minimum
            return

        previous_uptrend = self.is_uptrend if self.is_uptrend is not None else True
        stop = (
            maximum - self.multiplier * self.atr.value
            if previous_uptrend
            else minimum + self.multiplier * self.atr.value
        )
        previous_stop = self.value if self.value is not None else stop
        candidate = max(previous_stop, stop) if previous_uptrend else min(previous_stop, stop)
        is_uptrend = ohlc4 - candidate >= 0.0
        trend_changed = self.is_uptrend is not None and is_uptrend != previous_uptrend

        self._maximum = ohlc4 if trend_changed else maximum
        self._minimum = ohlc4 if trend_changed else minimum
        if trend_changed:
            self.value = (
                self._maximum - self.multiplier * self.atr.value
                if is_uptrend
                else self._minimum + self.multiplier * self.atr.value
            )
        else:
            self.value = candidate
        self.is_uptrend = is_uptrend

    def reset(self) -> None:
        self.atr.reset()
        self.value = None
        self.is_uptrend = None
        self._maximum = None
        self._minimum = None


class _RenkoEmulator:
    """Pine Renko brick UP/DN flags from FMZ 5294."""

    def __init__(self) -> None:
        self.renko_up = 0.0
        self.renko_dn = 0.0
        self._initialized = False
        self._prev_renko_up: float | None = None
        self._prev_renko_dn: float | None = None

    def update(self, *, close: float, htf_mid: float, htf_atr: float) -> tuple[bool, bool]:
        up = dn = False
        if not self._initialized:
            self.renko_up = htf_mid + htf_atr / 2.0
            self.renko_dn = htf_mid - htf_atr / 2.0
            self._initialized = True
            self._prev_renko_up = self.renko_up
            self._prev_renko_dn = self.renko_dn
            return up, dn

        prev_up = self._prev_renko_up
        prev_dn = self._prev_renko_dn
        assert prev_up is not None and prev_dn is not None
        height = prev_up - prev_dn
        changed = False

        if not changed and close >= prev_up + height * 3:
            changed = True
            up = True
            self.renko_up = prev_up + htf_atr * 3.0
            self.renko_dn = prev_up + htf_atr * 2.0
        elif not changed and close >= prev_up + height * 2:
            changed = True
            up = True
            self.renko_up = prev_up + htf_atr * 2.0
            self.renko_dn = prev_up + htf_atr
        elif not changed and close >= prev_up + height:
            changed = True
            up = True
            self.renko_up = prev_up + htf_atr
            self.renko_dn = prev_up
        elif not changed and close <= prev_dn - height * 3:
            changed = True
            dn = True
            self.renko_dn = prev_dn - htf_atr * 3.0
            self.renko_up = prev_dn - htf_atr * 2.0
        elif not changed and close <= prev_dn - height * 2:
            changed = True
            dn = True
            self.renko_dn = prev_dn - htf_atr * 2.0
            self.renko_up = prev_dn - htf_atr
        elif not changed and close <= prev_dn - height:
            changed = True
            dn = True
            self.renko_dn = prev_dn - htf_atr
            self.renko_up = prev_dn

        self._prev_renko_up = self.renko_up
        self._prev_renko_dn = self.renko_dn
        return up, dn

    def reset(self) -> None:
        self.renko_up = self.renko_dn = 0.0
        self._initialized = False
        self._prev_renko_up = None
        self._prev_renko_dn = None


class TripleVstopRenkoLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    vstop_length: PositiveInt = 26
    renko_atr_length: PositiveInt = 60
    warmup_days: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class TripleVstopRenkoLong(Strategy):
    """Triple ATR volatility stop plus Renko confirmation long-only.

    FMZ index 5294 (Intraday-Trend-Following-Strategy-with-Multiple-Stop-Loss.md).
    Executable Pine: three ohlc4 volatility stops (5/10/15 ATR); long when price
    stacks above all stops with Renko UP brick; exit on ``crossunder(close, vstopa)``
    or Renko DN. Short block is commented out in source. Chart ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``; Renko ``security(..., 240, ...)`` → ``4-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry, then latches
    until flat with nothing pending.
    """

    def __init__(self, config: TripleVstopRenkoLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        length = int(config.vstop_length)
        self._vstop_a = _Ohlc4VolatilityStop(length, 5.0)
        self._vstop_b = _Ohlc4VolatilityStop(length, 10.0)
        self._vstop_c = _Ohlc4VolatilityStop(length, 15.0)
        self._htf_atr = AverageTrueRange(
            int(config.renko_atr_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._renko = _RenkoEmulator()
        self._htf_mid = 0.0
        self._htf_atr_value = 0.0
        self._prev_close: float | None = None
        self._prev_vstop_a: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.htf_bar_type:
                self._update_htf(data)
            elif data.bar_type == self.signal_bar_type:
                self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.htf_bar_type:
            self._update_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if signals is None or self._has_pending():
            return
        if is_long and signals["exit_long"]:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if signals["long"] and not in_position:
            self._enter(OrderSide.BUY, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        signals = self._advance(bar, trade=True)
        if signals is None:
            return None
        enter_long, exit_long = signals
        return {"long": enter_long, "short": False, "exit_long": exit_long, "exit_short": False}

    def _update_htf(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._htf_atr.update_raw(high, low, close)
        if self._htf_atr.initialized:
            self._htf_mid = (high + low) / 2.0
            self._htf_atr_value = float(self._htf_atr.value)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        if not self._htf_atr.initialized:
            return None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ohlc4 = _ohlc4(bar)
        prev_close = self._prev_close
        prev_vstop_a = self._prev_vstop_a

        self._vstop_a.update(high=high, low=low, close=close, ohlc4=ohlc4)
        self._vstop_b.update(high=high, low=low, close=close, ohlc4=ohlc4)
        self._vstop_c.update(high=high, low=low, close=close, ohlc4=ohlc4)
        up, dn = self._renko.update(
            close=close,
            htf_mid=self._htf_mid,
            htf_atr=self._htf_atr_value,
        )

        if not self._vstop_a.initialized:
            self._prev_close = close
            self._prev_vstop_a = self._vstop_a.value
            return None

        va = float(self._vstop_a.value)
        vb = float(self._vstop_b.value)
        vc = float(self._vstop_c.value)
        long_condition = (
            close > va
            and close > vb
            and close > vc
            and va > vb > vc
            and up
        )
        exit_long = False
        if prev_close is not None and prev_vstop_a is not None:
            exit_long = crossed_under(prev_close, prev_vstop_a, close, va) or dn

        self._prev_close = close
        self._prev_vstop_a = va
        if not trade:
            return None
        return long_condition, exit_long

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._vstop_a.reset()
        self._vstop_b.reset()
        self._vstop_c.reset()
        self._htf_atr.reset()
        self._renko.reset()
        self._htf_mid = 0.0
        self._htf_atr_value = 0.0
        self._prev_close = None
        self._prev_vstop_a = None
        self._exit_pending = False
        self._deferred_entry = None
