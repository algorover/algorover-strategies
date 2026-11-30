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


STRATEGY_SLUG = "multi-ema5-10-50-interval-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MultiEma51050IntervalBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_a_length: PositiveInt = 5
    fast_b_length: PositiveInt = 10
    slow_length: PositiveInt = 50
    min_bars_between_trades: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 0.00005
    take_profit_pct: PositiveFloat = 0.0000833
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiEma51050IntervalBracketFlip(Strategy):
    """Dual fast EMA cross of EMA50 with bar spacing and pip brackets.

    FMZ index 4194 (Multi-EMA-Crossover-with-Time-Interval-Integration-Strategy.md).
    Long when EMA5 and EMA10 both cross above EMA50; short mirror below. Requires at
    least ``min_bars_between_trades`` bars since the prior signal; closes all before flip.
    Brackets use Pine pip distances (30/50 × mintick×10) as entry-close fractions at BTC
    scale. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A signal while positioned
    (flip or same-side re-entry, as in the source) closes the position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The bracket (the source loss exit) is armed when the entry is
    submitted; a bracket hit, or a position with no armed bracket or no strategy position
    record (e.g. after a restart), cancels open orders and closes reduce-only, latched
    until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    unarmed-position protection and exit latch.
    """

    def __init__(self, config: MultiEma51050IntervalBracketFlipConfig) -> None:
        super().__init__(config)
        if not 0.00001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.00001 and below 1 (fraction)")
        if config.take_profit_pct >= 1.0:
            raise ValueError("take_profit_pct must be below 1 (fraction)")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast_a = ExponentialMovingAverage(int(config.fast_a_length))
        self._ema_fast_b = ExponentialMovingAverage(int(config.fast_b_length))
        self._ema_slow = ExponentialMovingAverage(int(config.slow_length))
        self._prev_fast_a: float | None = None
        self._prev_fast_b: float | None = None
        self._prev_slow: float | None = None
        self._bars_since_trade = 10_000
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._exit_hit(high, low, is_long=is_long)

        long_sig, short_sig = self._advance(close, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if long_sig is None or self._has_pending():
            return
        if not long_sig and not short_sig:
            self._bars_since_trade += 1
            return
        if self._bars_since_trade < int(self.config.min_bars_between_trades):
            self._bars_since_trade += 1
            return

        side = OrderSide.BUY if long_sig else OrderSide.SELL
        self._bars_since_trade = 0
        if in_position:
            # Source closes any open position before every entry; open only once flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._strategy_position() is None or self._stop_price <= 0.0:
            # No strategy record or no armed bracket (e.g. restart): exit rather than hold.
            return True
        return self._bracket_hit(long=is_long, high=high, low=low)

    def _advance(self, close: float, *, trade: bool) -> tuple[bool | None, bool | None]:
        prev_a = self._prev_fast_a
        prev_b = self._prev_fast_b
        prev_slow = self._prev_slow
        self._ema_fast_a.update_raw(close)
        self._ema_fast_b.update_raw(close)
        self._ema_slow.update_raw(close)
        if not all(x.initialized for x in (self._ema_fast_a, self._ema_fast_b, self._ema_slow)):
            return None, None
        fast_a = float(self._ema_fast_a.value)
        fast_b = float(self._ema_fast_b.value)
        slow = float(self._ema_slow.value)
        long_sig = short_sig = False
        if trade and prev_a is not None and prev_b is not None and prev_slow is not None:
            long_sig = (
                _crossed_over(prev_a, prev_slow, fast_a, slow)
                and _crossed_over(prev_b, prev_slow, fast_b, slow)
            )
            short_sig = (
                _crossed_under(prev_a, prev_slow, fast_a, slow)
                and _crossed_under(prev_b, prev_slow, fast_b, slow)
            )
        self._prev_fast_a = fast_a
        self._prev_fast_b = fast_b
        self._prev_slow = slow
        if not trade:
            return None, None
        return long_sig, short_sig

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _clear_exit_state(self) -> None:
        self._clear_brackets()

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
        self._clear_exit_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _strategy_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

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
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if side == OrderSide.BUY:
            self._stop_price = price * (1.0 - sl)
            self._take_profit_price = price * (1.0 + tp)
        else:
            self._stop_price = price * (1.0 + sl)
            self._take_profit_price = price * (1.0 - tp)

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
        self._ema_fast_a.reset()
        self._ema_fast_b.reset()
        self._ema_slow.reset()
        self._prev_fast_a = None
        self._prev_fast_b = None
        self._prev_slow = None
        self._bars_since_trade = 10_000
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_brackets()
