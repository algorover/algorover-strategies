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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "leveraged-4h-breakout-margin-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class Leveraged4hBreakoutMarginFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    margin_call_equity: PositiveFloat = 25000.0
    use_margin_call: bool = True
    use_risk_management: bool = True
    stop_loss_pct: PositiveFloat = 0.000072
    take_profit_pct: PositiveFloat = 0.0072
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.002445
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.002934


class Leveraged4hBreakoutMarginFlip(Strategy):
    """4-hour prior-bar breakout flip with percent brackets and equity margin gate.

    FMZ index 5706. Pine uses ``security(..., '240', high[1]/low[1])`` on a daily
    chart; ported on ``4-HOUR-LAST-EXTERNAL`` bars where prior high/low match that
    feed. Long on ``crossover(close, prior_high)``; short on ``crossunder(close,
    prior_low)``; bracket exits plus opposite breakout flips. Pine absolute SL/TP
    offsets (5/500 price units) converted to entry-relative ``stop_loss_pct`` /
    ``take_profit_pct`` (~5/70k and 500/70k). Margin call closes all when equity
    <= ``margin_call_equity``. ``stop_loss_pct`` / ``take_profit_pct`` are fractions
    of the entry price.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot; the legacy fixed 1 x 4 contracts map
    to ``order_fraction`` at the real median price. The margin-call equity is the
    Runtime snapshot's current equity (no account balance reads). An opposite
    breakout closes the open position reduce-only first and defers the new side until
    ``on_position_closed`` proves the account flat with no pending orders. Bracket
    and margin-call exits cancel open orders and latch reduce-only closing until flat
    with nothing pending; no entry on that path. After a restart the bracket entry is
    rebuilt from the actual average entry price; a net position without a strategy
    position record is closed.

    Changelog 2026-08-21: fix SL/TP pct scale (was 1%/100%, not Pine point offsets).
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, snapshot equity margin
    call, close-then-open flip, bracket rebuild from avg_px_open and exit latch.
    """

    def __init__(self, config: Leveraged4hBreakoutMarginFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.000001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction of at least 0.000001 and below 1")
        if not 0.0 < config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be a fraction below 1")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._since_buy = 10**9
        self._since_sell = 10**9
        self._entry_price: float | None = None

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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if self._margin_called(close):
            self._entry_price = None
            self._latch_exit(in_position)
            return
        if in_position and self._entry_price is None and not self._rebuild_entry():
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._latch_exit(in_position)
            return

        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        flip = (is_long and signals["sell"]) or (is_short and signals["buy"])
        can_trade = self._can_trade(close)
        risk_close = (is_long and signals["close_long"]) or (is_short and signals["close_short"])
        if risk_close and not (flip and can_trade):
            # Bracket exit (or an opposite breakout while entries are blocked): no entry.
            self._entry_price = None
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if not can_trade:
            return

        if signals["buy"] and not is_long:
            self._open_or_defer(OrderSide.BUY, close, reverse=is_short)
        elif signals["sell"] and not is_short:
            self._open_or_defer(OrderSide.SELL, close, reverse=is_long)

    def _open_or_defer(self, side: OrderSide, price: float, *, reverse: bool) -> None:
        if reverse:
            # Close the opposite position first; open only once actually flat.
            self._entry_price = None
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

    def _rebuild_entry(self) -> bool:
        """Restart: rebuild the bracket entry from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._entry_price = entry
        return True

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prior_high = self._prev_high
        prior_low = self._prev_low
        prior_close = self._prev_close

        buy_trigger = sell_trigger = False
        if trade and prior_high is not None and prior_low is not None and prior_close is not None:
            buy_trigger = _crossed_over(prior_close, prior_high, close, prior_high)
            sell_trigger = _crossed_under(prior_close, prior_low, close, prior_low)

        if buy_trigger:
            self._since_buy = 0
            self._since_sell += 1
        elif sell_trigger:
            self._since_sell = 0
            self._since_buy += 1
        else:
            self._since_buy += 1
            self._since_sell += 1

        buy_trend = self._since_sell > self._since_buy
        sell_trend = self._since_sell < self._since_buy

        close_long = close_short = False
        if trade and self._entry_price is not None:
            entry = self._entry_price
            sl = float(self.config.stop_loss_pct)
            tp = float(self.config.take_profit_pct)
            if buy_trend:
                sl_price = entry * (1.0 - sl)
                tp_price = entry * (1.0 + tp)
                sl_hit = _crossed_under(prior_close or close, sl_price, low, sl_price)
                tp_hit = _crossed_over(prior_close or close, tp_price, high, tp_price)
            else:
                sl_price = entry * (1.0 + sl)
                tp_price = entry * (1.0 - tp)
                sl_hit = _crossed_over(prior_close or close, sl_price, high, sl_price)
                tp_hit = _crossed_under(prior_close or close, tp_price, low, tp_price)
            risk_exit = self.config.use_risk_management and (sl_hit or tp_hit)
            close_long = buy_trend and (risk_exit or sell_trigger)
            close_short = sell_trend and (risk_exit or buy_trigger)

        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

        if not trade or prior_high is None or prior_low is None:
            return None
        return {
            "buy": buy_trigger,
            "sell": sell_trigger,
            "close_long": close_long,
            "close_short": close_short,
        }

    def _can_trade(self, price: float) -> bool:
        if not self.config.use_margin_call:
            return True
        equity = self._equity(price)
        return equity is None or equity > float(self.config.margin_call_equity)

    def _margin_called(self, price: float) -> bool:
        if not self.config.use_margin_call:
            return False
        equity = self._equity(price)
        return equity is not None and equity <= float(self.config.margin_call_equity)

    def _equity(self, price: float) -> float | None:
        """Runtime snapshot current equity (no account balance reads)."""
        snapshot = account_exposure_snapshot(
            self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
        )
        return snapshot.current_equity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._entry_price = price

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
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._since_buy = 10**9
        self._since_sell = 10**9
        self._entry_price = None
        self._exit_pending = False
        self._deferred_entry = None
