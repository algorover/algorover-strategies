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

STRATEGY_SLUG = "ema-crossover-trend-following"


class EmaCrossoverTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 9
    ema_slow: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    fill_stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class EmaCrossoverTrendFollowing(Strategy):
    """Trade EMA crossovers with the source strategy's long-only bracket exit.

    FMZ 438034 enters long when EMA(9) crosses above EMA(21) with the close
    above EMA(21), and enters short on the mirrored condition. The Pine source
    attaches its rolling stop and take-profit only to the long entry. It does
    not contain the MACD confirmation described by its title and prose.

    Managed runtime contract: one netting position. Openings are sized by the shared
    capital-fraction decision (``initial_capital x leverage x order_fraction``, replacing
    the legacy account-balance ``notional_fraction``) against the Runtime exposure
    snapshot. A reversal closes the old side reduce-only first and opens the new side
    only once flat with no working orders. The source long bracket re-anchors to every
    completed close, so it is kept unchanged but is not a loss exit. Migration-added
    loss exit (not in the source): ``fill_stop_loss_pct`` from the actual average fill,
    both sides, checked on completed bar lows (long) / highs (short) and derived from
    the cached position on every bar, so a restarted position (whose rolling bracket
    reference is lost) is still protected. The stop cancels open orders and latches
    reduce-only closes until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversals, fill_stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaCrossoverTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.ema_fast >= config.ema_slow:
            raise ValueError("ema_fast must be less than ema_slow")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.take_profit_pct < 0.1:
            raise ValueError("take_profit_pct must be at least 0.1")
        if not 0.1 <= config.fill_stop_loss_pct < 100.0:
            raise ValueError("fill_stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.ema_fast))
        self._slow = ExponentialMovingAverage(int(config.ema_slow))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._long_exit_reference: float | None = None
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None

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
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._pending_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(bar)):
            self._long_exit_reference = None
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None:
            return

        if is_long and self._long_exit_reference is not None:
            exit_reason = self._long_exit_reason(bar, self._long_exit_reference)
            if exit_reason is not None:
                if not self._has_pending():
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._long_exit_reference = None
                return

        if self._has_pending():
            return

        close = bar.close.as_double()
        long_signal, short_signal = signals
        if long_signal:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
            self._long_exit_reference = close
        elif short_signal:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)
            self._long_exit_reference = None
        elif is_long:
            # Pine recalculates both long exit levels from every completed close.
            self._long_exit_reference = close
        else:
            self._long_exit_reference = None

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not (self._fast.initialized and self._slow.initialized):
            return None

        fast = float(self._fast.value)
        slow = float(self._slow.value)
        signals = self._cross_signals(
            self._previous_fast,
            self._previous_slow,
            fast,
            slow,
            close,
        )
        self._previous_fast = fast
        self._previous_slow = slow
        return signals if trade else None

    @staticmethod
    def _cross_signals(
        previous_fast: float | None,
        previous_slow: float | None,
        fast: float,
        slow: float,
        close: float,
    ) -> tuple[bool, bool]:
        if previous_fast is None or previous_slow is None:
            return False, False
        crossed_above = previous_fast <= previous_slow and fast > slow
        crossed_below = previous_fast >= previous_slow and fast < slow
        return crossed_above and close > slow, crossed_below and close < slow

    def _long_exit_reason(self, bar: Bar, reference_close: float) -> str | None:
        stop = reference_close * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        take = reference_close * (1.0 + float(self.config.take_profit_pct) / 100.0)
        low = bar.low.as_double()
        high = bar.high.as_double()
        stop_hit = low <= stop
        take_hit = high >= take
        if stop_hit and take_hit:
            open_ = bar.open.as_double()
            return "take_profit" if abs(high - open_) <= abs(open_ - low) else "stop_loss"
        if stop_hit:
            return "stop_loss"
        if take_hit:
            return "take_profit"
        return None

    # ------------------------------------------------------------ risk exits

    def on_position_closed(self, event) -> None:
        if self._exit_pending:
            if not self._open_positions() and not self._has_pending():
                self._exit_pending = False
            return
        self._try_pending_entry()

    def _stop_hit(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        if not positions:
            # Net position without a strategy position record: exit rather than hold it.
            return True
        pct = float(self.config.fill_stop_loss_pct)
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                return True
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only; open only once flat with nothing pending."""
        self._pending_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_entry = None
        self._enter(*pending)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float):
        """Size the opening order from the Runtime snapshot (never assumes flat/zero)."""
        assert self.instrument is not None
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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._long_exit_reference = None
        self._exit_pending = False
        self._pending_entry = None
