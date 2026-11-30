from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-vol-martingale-bracket-flip"


def stop_loss_hit(side: int, low: float, high: float, average_entry: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar touched the percent stop from the actual average entry."""
    if side > 0:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side < 0:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


class MomentumVolMartingaleBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    momentum_window: PositiveInt = 21
    volatility_threshold: PositiveFloat = 0.02
    take_profit_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 2.0
    martingale_multiplier: PositiveFloat = 2.0
    max_lot_multiplier: PositiveFloat = 2.0
    hard_stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.79


class MomentumVolMartingaleBracketFlip(Strategy):
    """SMA momentum with volatility filter, martingale sizing, percent brackets.

    FMZ index 5223 (Adaptive-Momentum-Martingale-Trading-System.md).
    ``momentum = SMA(close,21) - close``; enter long/short when momentum sign
    matches and ``stdev(close,21) > volatility_threshold``. Martingale doubles
    effective size after a losing bracket exit (capped). Brackets refreshed from
    signal-bar close. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Pine fixed ``qty`` replaced by ``order_fraction * lot_multiplier``.
    2026-08-20 review: flip on opposite signal while in position (Pine ``strategy.entry``).

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders use the shared
    managed capital-fraction decision with the Runtime exposure snapshot and the
    martingale lot multiplier as a bounded ``strategy_size_multiplier`` (at most
    ``max_lot_multiplier``); sizing no longer reads the account balance. Opposite
    signals close reduce-only first and open only after ``on_position_closed``
    proves the account flat with nothing pending. An added ``hard_stop_loss_pct``
    stop from the actual average entry, the close brackets, and a position
    without an average entry cancel open orders and latch reduce-only closes.
    """

    def __init__(self, config: MomentumVolMartingaleBracketFlipConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.hard_stop_loss_pct < 100.0:
            raise ValueError("hard_stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        largest_multiplier = max(1.0, float(config.max_lot_multiplier))
        if config.order_fraction * largest_multiplier > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_lot_multiplier exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._momentum_sma = SimpleMovingAverage(int(config.momentum_window))
        self._close_history: deque[float] = deque(maxlen=int(config.momentum_window))
        self._lot_multiplier = 1.0
        self._tp_price = 0.0
        self._sl_price = 0.0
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
        state = self._advance(bar, trade=True)

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        elif is_long or is_short:
            entry = self._avg_entry_price()
            if entry <= 0.0:
                self._clear_brackets()
                self._latch_exit(True)
                return
            if stop_loss_hit(
                1 if is_long else -1,
                bar.low.as_double(),
                bar.high.as_double(),
                entry,
                float(self.config.hard_stop_loss_pct),
            ):
                self._on_exit(close, is_long=is_long)
                self._latch_exit(True)
                return
        if state is None:
            return

        if is_long:
            if close >= self._tp_price or close <= self._sl_price:
                self._on_exit(close, is_long=True)
                self._latch_exit(True)
            elif state["short_condition"]:
                self._on_exit(close, is_long=True)
                self._reverse(OrderSide.SELL, close)
            elif state["long_condition"]:
                self._set_brackets_long(close)
            return
        if is_short:
            if close <= self._tp_price or close >= self._sl_price:
                self._on_exit(close, is_long=False)
                self._latch_exit(True)
            elif state["long_condition"]:
                self._on_exit(close, is_long=False)
                self._reverse(OrderSide.BUY, close)
            elif state["short_condition"]:
                self._set_brackets_short(close)
            return

        if self._has_pending():
            return

        if state["long_condition"]:
            self._set_brackets_long(close)
            self._enter(OrderSide.BUY, close)
        elif state["short_condition"]:
            self._set_brackets_short(close)
            self._enter(OrderSide.SELL, close)

    def _reverse(self, side: OrderSide, close: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        if side == OrderSide.BUY:
            self._set_brackets_long(close)
        else:
            self._set_brackets_short(close)
        self._enter(side, close)

    def _on_exit(self, close: float, *, is_long: bool) -> None:
        """Update the martingale multiplier from the exit close and clear brackets."""
        entry = self._avg_entry_price()
        won = (close > entry) if is_long else (close < entry)
        if won:
            self._lot_multiplier = 1.0
        else:
            self._lot_multiplier = min(
                self._lot_multiplier * float(self.config.martingale_multiplier),
                float(self.config.max_lot_multiplier),
            )
        self._clear_brackets()

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._momentum_sma.update_raw(close)
        self._close_history.append(close)
        if not self._momentum_sma.initialized or len(self._close_history) < int(self.config.momentum_window):
            return None

        momentum = float(self._momentum_sma.value) - close
        volatility = pstdev(self._close_history)
        threshold = float(self.config.volatility_threshold)
        long_condition = momentum > 0.0 and volatility > threshold
        short_condition = momentum < 0.0 and volatility > threshold
        if not trade:
            return None
        return {"long_condition": long_condition, "short_condition": short_condition}

    def _set_brackets_long(self, close: float) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        self._tp_price = close * (1.0 + tp)
        self._sl_price = close * (1.0 - sl)

    def _set_brackets_short(self, close: float) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        self._tp_price = close * (1.0 - tp)
        self._sl_price = close * (1.0 + sl)

    def _clear_brackets(self) -> None:
        self._tp_price = 0.0
        self._sl_price = 0.0

    def _avg_entry_price(self) -> float:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price, self._lot_multiplier)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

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

    def _qty(self, price: float, multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
                strategy_size_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
        self._momentum_sma.reset()
        self._close_history.clear()
        self._lot_multiplier = 1.0
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
