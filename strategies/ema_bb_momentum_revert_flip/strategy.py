from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema-bb-momentum-revert-flip"


class EmaBbMomentumRevertFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_length: PositiveInt = 50
    long_ema_length: PositiveInt = 400
    bb_length: PositiveInt = 20
    bb_std: PositiveFloat = 2.0
    use_momentum: bool = True
    use_mean_reversion: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class EmaBbMomentumRevertFlip(Strategy):
    """EMA momentum cross plus Bollinger mean-reversion entries.

    FMZ index 5164 — Combined-Momentum-and-Mean-Reversion-High-Frequency-Quantitative-Strategy.md.
    Momentum long/short on fast/slow EMA cross; BB long when close crosses above the lower
    band and short when close crosses below the upper band. Pine applies four independent
    ``strategy.entry`` blocks in order (momentum long, momentum short, BB long, BB short);
    the last fired side wins when modules disagree on the same bar. Source backtest
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL`` (narrative mentions 5m; executable header wins).
    Review 2026-08-20: apply Pine entry order instead of long-priority OR merge.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes reduce-only first and opens in
    ``on_position_closed`` only when flat with no pending orders. A percent stop from the
    actual average fill (``avg_px_open``), checked on completed bars, cancels open orders
    and closes reduce-only, latching until flat with nothing pending; it is read from the
    live position every bar, so a position found after a restart is protected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    avg-fill percent stop and exit latch.
    """

    def __init__(self, config: EmaBbMomentumRevertFlipConfig) -> None:
        super().__init__(config)
        if config.short_ema_length >= config.long_ema_length:
            raise ValueError("short_ema_length must be less than long_ema_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not config.allow_long and not config.allow_short:
            raise ValueError("allow_long and allow_short cannot both be false")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.short_ema_length))
        self._slow = ExponentialMovingAverage(int(config.long_ema_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 1)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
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
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            is_long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
        )
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        mom_long, mom_short, bb_long, bb_short = signals
        side: OrderSide | None = None
        if self.config.use_momentum and mom_long and self.config.allow_long:
            side = OrderSide.BUY
        if self.config.use_momentum and mom_short and self.config.allow_short:
            side = OrderSide.SELL
        if self.config.use_mean_reversion and bb_long and self.config.allow_long:
            side = OrderSide.BUY
        if self.config.use_mean_reversion and bb_short and self.config.allow_short:
            side = OrderSide.SELL
        if side is None:
            return
        if (side is OrderSide.BUY and is_long) or (side is OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_std) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._closes.append(close)
        bands = self._bands()
        mom_long = mom_short = bb_long = bb_short = False
        if (
            self._fast.initialized
            and self._slow.initialized
            and bands is not None
            and prev_close is not None
            and prev_fast is not None
            and prev_slow is not None
            and prev_upper is not None
            and prev_lower is not None
        ):
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            _, upper, lower = bands
            if _crossed_over(prev_fast, prev_slow, fast_val, slow_val):
                mom_long = True
            elif _crossed_under(prev_fast, prev_slow, fast_val, slow_val):
                mom_short = True
            if _crossed_over(prev_close, prev_lower, close, lower):
                bb_long = True
            elif _crossed_under(prev_close, prev_upper, close, upper):
                bb_short = True
            self._prev_fast = fast_val
            self._prev_slow = slow_val
            self._prev_upper = upper
            self._prev_lower = lower
        elif bands is not None:
            _, upper, lower = bands
            self._prev_upper = upper
            self._prev_lower = lower
            if self._fast.initialized and self._slow.initialized:
                self._prev_fast = float(self._fast.value)
                self._prev_slow = float(self._slow.value)
        self._prev_close = close
        if not trade:
            return None
        return mom_long, mom_short, bb_long, bb_short

    def _stop_hit(self, *, is_long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill; stateless, so it survives restarts."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        avg = float(positions[0].avg_px_open)
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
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

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._closes.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._exit_pending = False
        self._deferred_entry = None
