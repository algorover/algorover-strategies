from __future__ import annotations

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


STRATEGY_SLUG = "mtf-ema8-20-align-scalp-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class MtfEma820AlignScalpFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ltf_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    htf1_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    fast_ema_length: PositiveInt = 8
    slow_ema_length: PositiveInt = 20
    take_profit_pct: PositiveFloat = 0.00075
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfEma820AlignScalpFlip(Strategy):
    """MTF EMA8/20 sticky alignment scalp with percent take-profit.

    FMZ index 4095 (Multi-Timeframe-Trend-Tracking-Intraday-Scalping-Strategy.md).
    Enter long when 5m/15m/60m all have fast EMA>slow EMA on rising edge; short symmetric.
    Exit at take-profit (Pine ``profit=52`` currency units → ``take_profit_pct`` at ~70k).
    Source ``basePeriod: 1h`` → trade on ``1-HOUR``; 5m/15m feeds via security (30m omitted).
    Review 2026-08-18: signal bar was 5m (intra-hour edges); fixed to 1h to match Pine chart TF.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source has only a take-profit, so ``stop_loss_pct`` from the
    actual average fill (``avg_px_open``) is checked on every completed signal bar; it
    cancels open orders and closes reduce-only, latching until flat with nothing pending.
    After a restart the take-profit is rebuilt from ``avg_px_open``; a net position
    without a strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    avg_px_open stop, take-profit restore and exit latch.
    """

    def __init__(self, config: MtfEma820AlignScalpFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self.ltf_bar_type = _derive_bar_type(config.instrument_id, config.ltf_bar_spec)
        self.htf1_bar_type = _derive_bar_type(config.instrument_id, config.htf1_bar_spec)
        fast = int(config.fast_ema_length)
        slow = int(config.slow_ema_length)
        self._fast_5 = ExponentialMovingAverage(fast)
        self._slow_5 = ExponentialMovingAverage(slow)
        self._fast_15 = ExponentialMovingAverage(fast)
        self._slow_15 = ExponentialMovingAverage(slow)
        self._fast_60 = ExponentialMovingAverage(fast)
        self._slow_60 = ExponentialMovingAverage(slow)
        self._long_5 = False
        self._short_5 = False
        self._long_15 = False
        self._long_60 = False
        self._short_15 = False
        self._short_60 = False
        self._prev_long = False
        self._prev_short = False
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (self.signal_bar_type, self.ltf_bar_type, self.htf1_bar_type):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.ltf_bar_type:
            self._advance_ltf(data)
        elif data.bar_type == self.htf1_bar_type:
            self._advance_htf1(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.ltf_bar_type:
            self._advance_ltf(bar)
            return
        if bar.bar_type == self.htf1_bar_type:
            self._advance_htf1(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance_signal(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._take_profit_price <= 0.0:
            # Restart: rebuild the take-profit from the actual average fill.
            self._restore_take_profit(is_long=is_long)
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        elif is_long and self._take_profit_price > 0.0 and high >= self._take_profit_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._take_profit_price = 0.0
            is_long = in_position = False
        elif is_short and self._take_profit_price > 0.0 and low <= self._take_profit_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._take_profit_price = 0.0
            is_short = in_position = False

        if signals is None or self._has_pending():
            return

        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self._take_profit_price = 0.0
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance_ltf(self, bar: Bar) -> None:
        c = bar.close.as_double()
        self._fast_5.update_raw(c)
        self._slow_5.update_raw(c)
        if self._fast_5.initialized and self._slow_5.initialized:
            fast = float(self._fast_5.value)
            slow = float(self._slow_5.value)
            self._long_5 = fast > slow
            self._short_5 = fast < slow

    def _advance_htf1(self, bar: Bar) -> None:
        c = bar.close.as_double()
        self._fast_15.update_raw(c)
        self._slow_15.update_raw(c)
        if self._fast_15.initialized and self._slow_15.initialized:
            fast = float(self._fast_15.value)
            slow = float(self._slow_15.value)
            self._long_15 = fast > slow
            self._short_15 = fast < slow

    def _advance_signal(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        c = bar.close.as_double()
        self._fast_60.update_raw(c)
        self._slow_60.update_raw(c)
        if not self._fast_60.initialized or not self._slow_60.initialized:
            return None
        if not self._fast_5.initialized or not self._slow_5.initialized:
            return None
        fast_60 = float(self._fast_60.value)
        slow_60 = float(self._slow_60.value)
        self._long_60 = fast_60 > slow_60
        self._short_60 = fast_60 < slow_60
        is_long = self._long_5 and self._long_15 and self._long_60
        is_short = self._short_5 and self._short_15 and self._short_60
        long_edge = is_long and not self._prev_long
        short_edge = is_short and not self._prev_short
        self._prev_long = is_long
        self._prev_short = is_short
        if not trade:
            return None
        return {"long": long_edge, "short": short_edge}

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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """stop_loss_pct from the actual average fill; missing record means exit."""
        entry = self._strategy_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )
        tp = float(self.config.take_profit_pct)
        self._take_profit_price = price * (1.0 + tp) if side == OrderSide.BUY else price * (1.0 - tp)

    def _restore_take_profit(self, *, is_long: bool) -> None:
        entry = self._strategy_entry()
        if entry is None:
            return
        tp = float(self.config.take_profit_pct)
        self._take_profit_price = entry * (1.0 + tp) if is_long else entry * (1.0 - tp)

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
        for bar_type in (self.signal_bar_type, self.ltf_bar_type, self.htf1_bar_type):
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._fast_5.reset()
        self._slow_5.reset()
        self._fast_15.reset()
        self._slow_15.reset()
        self._fast_60.reset()
        self._slow_60.reset()
        self._long_5 = False
        self._short_5 = False
        self._long_15 = False
        self._long_60 = False
        self._short_15 = False
        self._short_60 = False
        self._prev_long = False
        self._prev_short = False
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
