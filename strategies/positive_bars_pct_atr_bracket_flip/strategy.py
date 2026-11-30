from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "positive-bars-pct-atr-bracket-flip"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class PositiveBarsPctAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 13
    upper_limit: PositiveFloat = 70.0
    lower_limit: PositiveFloat = 30.0
    allow_direct_reverse: bool = True
    reverse_trades: bool = False
    use_stop_bracket: bool = True
    atr_length: PositiveInt = 14
    atr_multiple: PositiveFloat = 10.0
    take_profit_rr: PositiveFloat = 1.6
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class PositiveBarsPctAtrBracketFlip(Strategy):
    """Positive-bar percentage threshold flip with entry-bar ATR bracket.

    FMZ index 5209 (Positive-Bars-Percentage-Breakout-Strategy.md). Counts
    ``close > open`` bars in the lookback window; long when pct >= upper limit,
    short when pct <= lower limit. Default Pine uses direct position reverse
    (DPR) and ATR stop brackets frozen at entry. Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy 30% of account balance maps to ``order_fraction``
    0.3 at leverage 1). An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with
    no pending orders; it never opens while the opposite position is live. The ATR
    stop/take-profit bracket (frozen from the signal bar) is kept as a completed-bar
    check. The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry price;
    it also protects a restored position without bracket state or with the bracket
    disabled. Bracket and stop exits latch (cancel open orders, keep closing) until flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: PositiveBarsPctAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.lower_limit >= config.upper_limit:
            raise ValueError("lower_limit must be less than upper_limit")
        if config.atr_multiple < 0.1:
            raise ValueError("atr_multiple must be at least 0.1")
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._bars: deque[tuple[float, float]] = deque(maxlen=int(config.lookback))
        self._long_stop = 0.0
        self._long_tp = 0.0
        self._short_stop = 0.0
        self._short_tp = 0.0
        self._plan: dict[OrderSide, tuple[float, float]] = {}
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        buy_sig, sell_sig = self._signals(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and (
            self._stop_hit(high, low, is_long=is_long)
            or self._bracket_hit(high, low, is_long=is_long)
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not buy_sig and not sell_sig):
            return
        if buy_sig and not is_long:
            side = OrderSide.BUY
        elif sell_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        self._plan_bracket(side, bar, close)
        if in_position:
            # Close the opposite position first; open only once actually flat.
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _signals(self, bar: Bar) -> tuple[bool, bool]:
        buy_sig, sell_sig = self._advance(bar, trade=True)
        if self.config.reverse_trades:
            buy_sig, sell_sig = sell_sig, buy_sig
        return buy_sig, sell_sig

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if not self.config.use_stop_bracket:
            return False
        if is_long:
            return (self._long_stop > 0.0 and low <= self._long_stop) or (
                self._long_tp > 0.0 and high >= self._long_tp
            )
        return (self._short_stop > 0.0 and high >= self._short_stop) or (
            self._short_tp > 0.0 and low <= self._short_tp
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._bars.append((open_, close))
        self._atr.update_raw(high, low, close)

        if len(self._bars) < int(self.config.lookback) or not self._atr.initialized:
            return False, False

        positive = sum(1 for o, c in self._bars if c > o)
        pct = positive / float(self.config.lookback) * 100.0
        buy_sig = pct >= float(self.config.upper_limit)
        sell_sig = pct <= float(self.config.lower_limit)
        if not trade:
            return False, False
        return buy_sig, sell_sig

    def _plan_bracket(self, side: OrderSide, bar: Bar, close: float) -> None:
        """Freeze the source ATR bracket from the signal bar for the coming entry."""
        self._plan = {}
        if not self.config.use_stop_bracket:
            return
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        offset = float(self._atr.value) * float(self.config.atr_multiple)
        rr = float(self.config.take_profit_rr)
        if side == OrderSide.BUY:
            stop = ohlc4 - offset
            risk = max(close - stop, 1e-9)
            self._plan[side] = (stop, close + risk * rr)
        else:
            stop = ohlc4 + offset
            risk = max(stop - close, 1e-9)
            self._plan[side] = (stop, close - risk * rr)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._clear_brackets()
        plan = self._plan.pop(side, None)
        if plan is None:
            return
        if side == OrderSide.BUY:
            self._long_stop, self._long_tp = plan
        else:
            self._short_stop, self._short_tp = plan

    def _clear_brackets(self) -> None:
        self._long_stop = self._long_tp = 0.0
        self._short_stop = self._short_tp = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._exit_pending = False
        self._deferred_entry = None
        self._plan = {}
        self._atr.reset()
        self._bars.clear()
        self._long_stop = self._long_tp = 0.0
        self._short_stop = self._short_tp = 0.0
