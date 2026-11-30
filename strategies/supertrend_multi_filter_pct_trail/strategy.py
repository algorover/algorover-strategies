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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-multi-filter-pct-trail"


class _PineSupertrend:
    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr_period = atr_period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close

        prior_atr = self.atr
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.atr_period:
                return None
            self.atr = sum(self.true_ranges) / self.atr_period
        else:
            self.atr = (self.atr * (self.atr_period - 1) + true_range) / self.atr_period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_atr is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.direction = direction
        self.supertrend = lower_band if direction == -1 else upper_band
        return direction

    @property
    def initialized(self) -> bool:
        return self.direction is not None


class SupertrendMultiFilterPctTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    long_stop_loss_pct: PositiveFloat = 0.01
    short_stop_loss_pct: PositiveFloat = 0.01
    long_take_profit_pct: PositiveFloat = 0.01
    short_take_profit_pct: PositiveFloat = 0.01
    use_trailing_stop_loss: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class SupertrendMultiFilterPctTrail(Strategy):
    """SuperTrend direction entries with percent stop trail (filters default off).

    FMZ index 4338 (SuperTrend-Trading-Strategy-with-Multiple-Filters.md).
    Long when Pine ``direction < 0`` (bullish band); short when bearish. Optional
    MACD/EMA/Stoch/MFI/CCI/TRAMA filters default disabled. Trailing mode closes
    on percent stop from average entry; fixed TP/SL branch when trailing off.
    ``isLong``/``isShort`` latch like Pine (not cleared on stop-out). Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Pine short filter uses
    ``long_macd_filter`` in source; omitted because ``use_macd_filter`` defaults false.
    Review 2026-08-19: keep direction latch across percent stop closes.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). An opposite-direction entry
    closes the open position reduce-only first and opens only in ``on_position_closed``
    once flat with no pending orders (the source sent one netting order). The percent
    stop from the average entry is the loss exit; a stop (or take-profit) hit cancels
    open orders and closes reduce-only, latched until flat with nothing pending. A net
    position without a position record is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal
    and percent stop exit latch.
    """

    def __init__(self, config: SupertrendMultiFilterPctTrailConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for pct in (config.long_stop_loss_pct, config.short_stop_loss_pct):
            if not 0.001 <= pct < 1.0:
                raise ValueError("stop-loss fractions must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._st = _PineSupertrend(int(config.atr_period), float(config.supertrend_factor))
        self._is_long_flag = False
        self._is_short_flag = False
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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        state = self._advance(bar, trade=True)
        if state is None:
            return
        close = bar.close.as_double()

        if in_position:
            avg = self._avg_entry()
            if (
                avg is None
                or (is_long and self._should_close_long(close, avg))
                or (is_short and self._should_close_short(close, avg))
            ):
                # Stop/take-profit hit, or a position without a record: latched exit.
                self._latch_exit(True)
                return

        if state["long"] and not self._is_long_flag and not is_long:
            entry = (OrderSide.BUY, close)
            self._is_long_flag = True
            self._is_short_flag = False
        elif state["short"] and not self._is_short_flag and not is_short:
            entry = (OrderSide.SELL, close)
            self._is_long_flag = False
            self._is_short_flag = True
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(iid, reduce_only=True)
            return
        self._open(*entry)

    def _should_close_long(self, close: float, avg: float) -> bool:
        stop = avg * (1.0 - float(self.config.long_stop_loss_pct))
        if self.config.use_trailing_stop_loss:
            return close < stop
        profit = avg * (1.0 + float(self.config.long_take_profit_pct))
        return close < stop or close > profit

    def _should_close_short(self, close: float, avg: float) -> bool:
        stop = avg * (1.0 + float(self.config.short_stop_loss_pct))
        if self.config.use_trailing_stop_loss:
            return close > stop
        profit = avg * (1.0 - float(self.config.short_take_profit_pct))
        return close > stop or close < profit

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        direction = self._st.update(high, low, close)
        if direction is None:
            return None
        bullish = direction < 0
        bearish = not bullish
        long_sig = bullish and not self._is_long_flag
        short_sig = bearish and not self._is_short_flag
        if not trade:
            return {"long": long_sig, "short": short_sig}
        return {"long": long_sig, "short": short_sig}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._st = _PineSupertrend(int(self.config.atr_period), float(self.config.supertrend_factor))
        self._is_long_flag = False
        self._is_short_flag = False
        self._exit_pending = False
        self._deferred_entry = None
