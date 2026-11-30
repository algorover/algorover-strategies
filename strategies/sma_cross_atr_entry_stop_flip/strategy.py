from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-cross-atr-entry-stop-flip"


class SmaCrossAtrEntryStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_length: PositiveInt = 15
    slow_sma_length: PositiveInt = 45
    atr_length: PositiveInt = 14
    atr_multiple: PositiveFloat = 2.0
    use_stop_loss: bool = True
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class SmaCrossAtrEntryStopFlip(Strategy):
    """SMA crossover flip with fixed ATR-multiple stop from entry price.

    FMZ index 4738 (最佳ATR停损倍数策略Best-ATR-Stop-Multiple-Strategy.md).
    Long on fast SMA crossing above slow SMA; short on crossunder. Stop distance
    is ATR at signal bar times multiplier, anchored to entry price while the
    corresponding trend leg is active. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Review 2026-08-20: ATR stop hits use Pine ``crossunder(low, stop[1])`` /
    ``crossover(high, stop[1])`` instead of a bare low/high comparison.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source ATR stop depends on trend-leg state that is not rebuilt after a restart and
    can be disabled, so the added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average entry
    (``avg_px_open``), then latches (cancel orders, keep closing) until flat with nothing
    pending; a position without a strategy record is closed the same way. A flip closes
    first and opens the new side only after ``on_position_closed`` proves the account flat.
    """

    def __init__(self, config: SmaCrossAtrEntryStopFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.fast_sma_length >= config.slow_sma_length:
            raise ValueError("fast_sma_length must be less than slow_sma_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._fast = SimpleMovingAverage(int(config.fast_sma_length))
        self._slow = SimpleMovingAverage(int(config.slow_sma_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._bars_since_buy = 10_000
        self._bars_since_sell = 10_000
        self._entry_price = 0.0
        self._entry_stop_atr = 0.0
        self._prev_long_stop = 0.0
        self._prev_short_stop = 999_999_999.0
        self._prev_high: float | None = None
        self._prev_low: float | None = None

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

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        buy_trend = self._bars_since_sell > self._bars_since_buy
        sell_trend = self._bars_since_sell < self._bars_since_buy
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(high, low, is_long=is_long)
        prev_high = self._prev_high
        prev_low = self._prev_low

        if (
            self.config.use_stop_loss
            and not risk_exit
            and not self._exit_pending
            and not self._has_pending()
        ):
            if is_long and buy_trend and self._prev_long_stop > 0.0:
                if (
                    prev_low is not None
                    and prev_low >= self._prev_long_stop
                    and low < self._prev_long_stop
                ):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif is_short and sell_trend and self._prev_short_stop < 999_999_000.0:
                if (
                    prev_high is not None
                    and prev_high <= self._prev_short_stop
                    and high > self._prev_short_stop
                ):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)

        enter_long, enter_short = self._advance(bar, trade=True)
        buy_trend = self._bars_since_sell > self._bars_since_buy
        sell_trend = self._bars_since_sell < self._bars_since_buy
        long_stop = 0.0
        short_stop = 999_999_999.0
        if self.config.use_stop_loss and self._atr.initialized:
            if buy_trend and self._entry_stop_atr > 0.0:
                long_stop = self._entry_price - self._entry_stop_atr
            if sell_trend and self._entry_stop_atr > 0.0:
                short_stop = self._entry_price + self._entry_stop_atr
        self._prev_long_stop = long_stop
        self._prev_short_stop = short_stop

        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if enter_long and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif enter_short and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

        self._prev_high = high
        self._prev_low = low

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._atr.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        enter_long = enter_short = False
        if self._fast.initialized and self._slow.initialized:
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            if trade and prev_fast is not None and prev_slow is not None:
                enter_long = prev_fast <= prev_slow and fast_val > slow_val
                enter_short = prev_fast >= prev_slow and fast_val < slow_val
                if enter_long:
                    self._bars_since_buy = 0
                    self._bars_since_sell += 1
                    self._entry_price = close
                    if self._atr.initialized:
                        self._entry_stop_atr = float(self._atr.value) * float(
                            self.config.atr_multiple,
                        )
                elif enter_short:
                    self._bars_since_sell = 0
                    self._bars_since_buy += 1
                    self._entry_price = close
                    if self._atr.initialized:
                        self._entry_stop_atr = float(self._atr.value) * float(
                            self.config.atr_multiple,
                        )
                else:
                    self._bars_since_buy += 1
                    self._bars_since_sell += 1
            self._prev_fast = fast_val
            self._prev_slow = slow_val
        return enter_long, enter_short

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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
        self._atr.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._bars_since_buy = 10_000
        self._bars_since_sell = 10_000
        self._entry_price = 0.0
        self._entry_stop_atr = 0.0
        self._prev_long_stop = 0.0
        self._prev_short_stop = 999_999_999.0
        self._prev_high = None
        self._prev_low = None
        self._exit_pending = False
        self._deferred_entry = None
