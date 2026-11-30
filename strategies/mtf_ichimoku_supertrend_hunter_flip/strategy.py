from __future__ import annotations

from collections import deque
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

STRATEGY_SLUG = "mtf-ichimoku-supertrend-hunter-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _DonchianMid:
    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (min(self._lows) + max(self._highs)) / 2.0

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


class _BlockySuperTrend:
    """Pine ``calcSuperTrend`` from TrendHunter (trend 1 bull, -1 bear)."""

    def __init__(self, period: int, multiplier: float) -> None:
        self.period = period
        self.multiplier = multiplier
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.up = 0.0
        self.down = 0.0
        self.trend = 1
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        src = (high + low) / 2.0
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        up = src - self.multiplier * self.atr
        up1 = self.up if self._initialized else up
        if prior_close is not None and prior_close > up1:
            up = max(up, up1)
        dn = src + self.multiplier * self.atr
        dn1 = self.down if self._initialized else dn
        if prior_close is not None and prior_close < dn1:
            dn = min(dn, dn1)
        if self._initialized and prior_close is not None:
            if self.trend == -1 and prior_close > dn1:
                self.trend = 1
            elif self.trend == 1 and prior_close < up1:
                self.trend = -1
        self.up = up
        self.down = dn
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self.true_ranges.clear()
        self.atr = None
        self.previous_close = None
        self.up = 0.0
        self.down = 0.0
        self.trend = 1
        self._initialized = False


class MtfIchimokuSupertrendHunterFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    ema_length: PositiveInt = 200
    supertrend_period: PositiveInt = 10
    supertrend_multiplier: PositiveFloat = 3.0
    conversion_periods: PositiveInt = 9
    base_periods: PositiveInt = 26
    lagging_span2_periods: PositiveInt = 52
    displacement: PositiveInt = 26
    allow_long: bool = True
    allow_short: bool = True
    price_outside_cloud: bool = True
    supertrend_filter: bool = True
    ema_outside_cloud: bool = True
    exit_htf_trail: bool = True
    exit_ltf_trail: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class MtfIchimokuSupertrendHunterFlip(Strategy):
    """Ichimoku cloud, HTF EMA, and dual SuperTrend sticky entries with ST exits.

    FMZ index 4085 (Multitimeframe-Trend-Hunter-Strategy.md). Executable Pine ``period: 1h``,
    ``basePeriod: 15m``; HTF ``60`` for EMA/Ichimoku/HTF SuperTrend; default filters price
    outside cloud, HTF SuperTrend direction, EMA outside cloud; exits on LTF/HTF ST cross.
    Source ``period: 1h`` → ``1-HOUR``.
    Review 2026-08-18: when HTF equals signal bar, run LTF entry/exit after HTF update.

    Changelog 2026-09-26 (Strategy Refactor V3): openings use the shared capital-fraction
    decision with the Runtime exposure snapshot (replacing the balance notional_fraction).
    An opposite signal closes reduce-only first and opens only in ``on_position_closed``
    once flat with nothing pending. SuperTrend exits can be disabled and are not a fixed
    loss bound, so ``stop_loss_pct`` from the actual average fill (``avg_px_open``) is
    checked on every completed signal bar (also after a restart); a position without a
    strategy position record is closed. Risk exits latch reduce-only closes until flat.
    """

    def __init__(self, config: MtfIchimokuSupertrendHunterFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        period = int(config.supertrend_period)
        mult = float(config.supertrend_multiplier)
        self._ltf_st = _BlockySuperTrend(period, mult)
        self._htf_st = _BlockySuperTrend(period, mult)
        self._htf_ema = ExponentialMovingAverage(int(config.ema_length))
        self._conversion = _DonchianMid(int(config.conversion_periods))
        self._base = _DonchianMid(int(config.base_periods))
        self._span_b = _DonchianMid(int(config.lagging_span2_periods))
        disp = int(config.displacement)
        self._ssa_hist: deque[float] = deque(maxlen=disp + 2)
        self._ssb_hist: deque[float] = deque(maxlen=disp + 2)
        self._ltf_close = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance_ltf(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            if self.htf_bar_type != self.signal_bar_type:
                return
        if bar.bar_type != self.signal_bar_type:
            return

        long_sig, short_sig, exit_long, exit_short = self._advance_ltf(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if exit_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if exit_short and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False

        if self._has_pending():
            return

        close = bar.close.as_double()
        if long_sig and self.config.allow_long and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and self.config.allow_short and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance_htf(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._htf_st.update(high, low, close)
        self._htf_ema.update_raw(close)
        self._conversion.update(high, low)
        self._base.update(high, low)
        self._span_b.update(high, low)
        if self._conversion.initialized and self._base.initialized:
            ssa = (self._conversion.value + self._base.value) / 2.0
            self._ssa_hist.append(ssa)
        if self._span_b.initialized:
            self._ssb_hist.append(self._span_b.value)

    def _cloud_top_bottom(self) -> tuple[float | None, float | None]:
        disp = int(self.config.displacement)
        if len(self._ssa_hist) <= disp or len(self._ssb_hist) <= disp:
            return None, None
        ssa = self._ssa_hist[-1 - disp]
        ssb = self._ssb_hist[-1 - disp]
        return max(ssa, ssb), min(ssa, ssb)

    def _check_long(self, close: float, ema: float, cloud_top: float, cloud_bottom: float) -> bool:
        checks: list[bool | None] = []
        if self.config.price_outside_cloud:
            checks.append(close > cloud_top)
        if self.config.supertrend_filter:
            checks.append(self._htf_st.initialized and self._htf_st.trend == 1)
        if self.config.ema_outside_cloud:
            checks.append(ema > cloud_top or ema < cloud_bottom)
        enabled = [c for c in checks if c is not None]
        return bool(enabled) and all(enabled)

    def _check_short(self, close: float, ema: float, cloud_top: float, cloud_bottom: float) -> bool:
        checks: list[bool | None] = []
        if self.config.price_outside_cloud:
            checks.append(close < cloud_bottom)
        if self.config.supertrend_filter:
            checks.append(self._htf_st.initialized and self._htf_st.trend == -1)
        if self.config.ema_outside_cloud:
            checks.append(ema > cloud_top or ema < cloud_bottom)
        enabled = [c for c in checks if c is not None]
        return bool(enabled) and all(enabled)

    def _advance_ltf(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ltf_close = close
        self._ltf_st.update(high, low, close)

        long_sig = short_sig = exit_long = exit_short = False
        if (
            trade
            and self._ltf_st.initialized
            and self._htf_st.initialized
            and self._htf_ema.initialized
        ):
            cloud_top, cloud_bottom = self._cloud_top_bottom()
            if cloud_top is not None and cloud_bottom is not None:
                ema = float(self._htf_ema.value)
                long_sig = self._check_long(close, ema, cloud_top, cloud_bottom)
                short_sig = self._check_short(close, ema, cloud_top, cloud_bottom)

            if self.config.exit_htf_trail:
                exit_long = exit_long or close < self._htf_st.up or self._htf_st.trend == -1
                exit_short = exit_short or close > self._htf_st.down or self._htf_st.trend == 1
            if self.config.exit_ltf_trail:
                exit_long = exit_long or close < self._ltf_st.up or self._ltf_st.trend == -1
                exit_short = exit_short or close > self._ltf_st.down or self._ltf_st.trend == 1

        return long_sig, short_sig, exit_long, exit_short

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        self._ltf_st.reset()
        self._htf_st.reset()
        self._htf_ema.reset()
        self._conversion.reset()
        self._base.reset()
        self._span_b.reset()
        self._ssa_hist.clear()
        self._ssb_hist.clear()
        self._ltf_close = 0.0
        self._exit_pending = False
        self._deferred_entry = None
