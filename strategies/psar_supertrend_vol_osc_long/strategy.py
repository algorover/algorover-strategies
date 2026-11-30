from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "psar-supertrend-vol-osc-long"


class _PineSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self.uptrend = True
        self.ep: float | None = None
        self.sar: float | None = None
        self.af = start
        self._prev_high = 0.0
        self._prev_low = 0.0
        self._prev_close = 0.0
        self._low_m2 = 0.0
        self._high_m2 = 0.0
        self._bar_index = -1

    def update(self, high: float, low: float, close: float) -> float | None:
        self._bar_index += 1
        if self._bar_index == 0:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return None
        first_trend_bar = False
        sar = self.sar
        if self._bar_index == 1:
            if close > self._prev_close:
                self.uptrend = True
                self.ep = high
                prev_sar = self._prev_low
                prev_ep = high
            else:
                self.uptrend = False
                self.ep = low
                prev_sar = self._prev_high
                prev_ep = low
            first_trend_bar = True
            sar = prev_sar + self._start * (prev_ep - prev_sar)
        elif sar is not None:
            if self.uptrend:
                if sar > low:
                    first_trend_bar = True
                    self.uptrend = False
                    sar = max(self.ep if self.ep is not None else high, high)
                    self.ep = low
                    self.af = self._start
            else:
                if sar < high:
                    first_trend_bar = True
                    self.uptrend = True
                    sar = min(self.ep if self.ep is not None else low, low)
                    self.ep = high
                    self.af = self._start
        if not first_trend_bar and sar is not None and self.ep is not None:
            if self.uptrend:
                if high > self.ep:
                    self.ep = high
                    self.af = min(self.af + self._increment, self._maximum)
            else:
                if low < self.ep:
                    self.ep = low
                    self.af = min(self.af + self._increment, self._maximum)
        if sar is not None:
            if self.uptrend:
                sar = min(sar, self._prev_low)
                if self._bar_index > 1:
                    sar = min(sar, self._low_m2)
            else:
                sar = max(sar, self._prev_high)
                if self._bar_index > 1:
                    sar = max(sar, self._high_m2)
        self.sar = sar
        self._low_m2 = self._prev_low
        self._high_m2 = self._prev_high
        self._prev_low = low
        self._prev_high = high
        self._prev_close = close
        return self.sar


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class _PineSupertrendBands:
    """Pine v5 ``ta.supertrend`` upper/lower bands for entry filters."""

    def __init__(self, atr_period: int, multiplier: float) -> None:
        self._atr = _WilderAtr(atr_period)
        self._multiplier = multiplier
        self._upper: float | None = None
        self._lower: float | None = None
        self._supertrend: float | None = None
        self.direction = 1

    @property
    def upper(self) -> float:
        return self._upper if self._upper is not None else 0.0

    @property
    def lower(self) -> float:
        return self._lower if self._lower is not None else 0.0

    @property
    def initialized(self) -> bool:
        return self._atr.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        prev_close = self._atr._prev_close
        atr_was_ready = self._atr.value is not None
        atr = self._atr.update(high, low, close)
        if atr is None:
            return
        midpoint = (high + low) / 2.0
        raw_upper = midpoint + self._multiplier * atr
        raw_lower = midpoint - self._multiplier * atr
        prev_upper = self._upper if self._upper is not None else raw_upper
        prev_lower = self._lower if self._lower is not None else raw_lower
        if prev_close is None or not (raw_lower > prev_lower or prev_close < prev_lower):
            self._lower = prev_lower
        else:
            self._lower = raw_lower
        if prev_close is None or not (raw_upper < prev_upper or prev_close > prev_upper):
            self._upper = prev_upper
        else:
            self._upper = raw_upper
        if not atr_was_ready or self._supertrend is None:
            self.direction = 1
        elif self._supertrend == prev_upper:
            self.direction = -1 if close > self._upper else 1
        else:
            self.direction = 1 if close < self._lower else -1
        self._supertrend = self._lower if self.direction == -1 else self._upper


class PsarSupertrendVolOscLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_max: PositiveFloat = 0.2
    st_atr_period: PositiveInt = 10
    st_multiplier: PositiveFloat = 3.0
    vo_short_length: PositiveInt = 14
    vo_long_length: PositiveInt = 28
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class PsarSupertrendVolOscLong(Strategy):
    """Parabolic SAR, SuperTrend, and volume oscillator long-only entries.

    FMZ index 4000 (Multi-Indicator-Trend-Following-Trading-Strategy-with-Parabolic-
    SAR-and-SuperTrend-Cloud.md). Long when close above SAR, above SuperTrend lower
    band, and volume oscillator positive; close long when all three flip bearish.
    No short entries in Pine. No backtest period in source → ``1-HOUR-LAST-EXTERNAL``.
    Changelog 2026-08-18: review — SuperTrend bands use prior-bar close persistence
    matching Pine ``ta.supertrend``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source has no
    loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that distance
    from the actual average entry (also after a restart); a net position without a
    strategy position record is closed. Risk exits latch until flat with nothing
    pending.
    """

    def __init__(self, config: PsarSupertrendVolOscLongConfig) -> None:
        super().__init__(config)
        if config.vo_short_length >= config.vo_long_length:
            raise ValueError("vo_short_length must be less than vo_long_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sar = _PineSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_max),
        )
        self._supertrend = _PineSupertrendBands(
            int(config.st_atr_period),
            float(config.st_multiplier),
        )
        self._vo_short = ExponentialMovingAverage(int(config.vo_short_length))
        self._vo_long = ExponentialMovingAverage(int(config.vo_long_length))
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        buy_sig, sell_sig = signals
        if buy_sig and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif sell_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        sar = self._sar.update(high, low, close)
        self._supertrend.update(high, low, close)
        self._vo_short.update_raw(volume)
        self._vo_long.update_raw(volume)
        if not (
            sar is not None
            and self._supertrend.initialized
            and self._vo_short.initialized
            and self._vo_long.initialized
        ):
            return None
        vo = float(self._vo_short.value) - float(self._vo_long.value)
        st_lower = self._supertrend.lower
        st_upper = self._supertrend.upper
        buy_sig = close > sar and close > st_lower and vo > 0.0
        sell_sig = close < sar and close < st_upper and vo < 0.0
        if not trade:
            return buy_sig, sell_sig
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
