from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "shadow-wick-stop-bracket-flip"


class ShadowWickStopBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    wick_body_mult: PositiveFloat = 1.0
    min_range_pct: PositiveFloat = 0.001
    tail_tolerance_pct: PositiveFloat = 0.0018
    stop_offset_pct: float = 0.0
    take_profit_pct: PositiveFloat = 0.002
    stop_loss_pct: PositiveFloat = 0.007
    trail_pct: float = 0.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ShadowWickStopBracketFlip(Strategy):
    """Long-upper-wick sell-stop / long-lower-wick buy-stop with percent brackets.

    FMZ index 4580 (影子交易策略Shadow-Trading-Strategy.md). Executable Pine maps
    a bullish bar with a long upper wick (``longcond``) to ``strategy.entry("short",
    stop=low)`` and a bearish bar with a long lower wick (``shortcond``) to
    ``strategy.entry("long", stop=high)``. Bars-only port arms those stops at
    signal-bar close and fills when a later bar's high/low reaches the level.
    Pine ``min``/``scarto``/``Target*10``/``Stop*10`` are FX-scale literals
    converted to percent of close. Trailing default 0 stays off. Source
    ``period: 10m`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 10m). Date gate
    ``year>2013 and month>1`` omitted (always true in the 90-day window).

    Changelog 2026-08-19: initial port.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces
    ``notional_fraction`` of the account balance; a triggered opposite stop closes
    reduce-only first and opens only once flat; bracket exits latch reduce-only
    closes, and brackets are rebuilt from the average fill when unrecorded.
    """

    def __init__(self, config: ShadowWickStopBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be in [0.0001, 1)")
        if not 0.0 < config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be in (0, 1)")
        if not 0.0 <= config.trail_pct < 1.0:
            raise ValueError("trail_pct must be in [0, 1)")
        if not 0.0 <= config.stop_offset_pct < 1.0:
            raise ValueError("stop_offset_pct must be in [0, 1)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._buy_stop_price: float | None = None
        self._sell_stop_price: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._high_water = 0.0
        self._low_water = 0.0
        self._trail_stop_price = 0.0
        self._bracket_side = 0
        self._exit_pending = False
        self._pending_reversal = 0
        self._pending_price: float | None = None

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
        side = self._current_side()

        # Risk exit runs before any resting-stop entry.
        if self._exit_pending:
            self._latch_exit(side)
        elif side != 0 and self._risk_exit_due(high=high, low=low, side=side):
            self._clear_brackets()
            self._latch_exit(side)
        else:
            self._trigger_resting_stops(bar)

        longcond, shortcond = self._advance(bar, trade=True)
        offset = close * float(self.config.stop_offset_pct)
        if shortcond:
            self._buy_stop_price = high + offset
        if longcond:
            self._sell_stop_price = low - offset

    def _risk_exit_due(self, *, high: float, low: float, side: int) -> bool:
        """Bracket check; rebuilds brackets from the average fill when unrecorded."""
        if self._bracket_side != side:
            average_entry = self._average_entry()
            if average_entry is None:
                return True
            self._arm_brackets(average_entry, is_long=side == 1)
        self._ratchet_trail(high=high, low=low, is_long=side == 1)
        return self._bracket_hit(high=high, low=low, is_long=side == 1)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        pinna_l = abs(high - close)
        pinna_s = abs(low - close)
        corpo = abs(close - open_)
        dim = abs(high - low)
        min_range = close * float(self.config.min_range_pct)
        scarto = close * float(self.config.tail_tolerance_pct)
        size = float(self.config.wick_body_mult)
        longcond = (
            dim > min_range
            and close > open_
            and pinna_l > corpo * size
            and (open_ - low) < scarto
        )
        shortcond = (
            dim > min_range
            and close < open_
            and pinna_s > corpo * size
            and (high - open_) < scarto
        )
        if not trade:
            return False, False
        return longcond, shortcond

    def _trigger_resting_stops(self, bar: Bar) -> None:
        if self._has_pending():
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_price = bar.open.as_double()
        buy_hit = self._buy_stop_price is not None and high >= self._buy_stop_price
        sell_hit = self._sell_stop_price is not None and low <= self._sell_stop_price
        if buy_hit and sell_hit:
            buy_distance = abs(open_price - float(self._buy_stop_price))
            sell_distance = abs(open_price - float(self._sell_stop_price))
            if buy_distance <= sell_distance:
                self._fill_stop(OrderSide.BUY, float(self._buy_stop_price))
                self._buy_stop_price = None
            else:
                self._fill_stop(OrderSide.SELL, float(self._sell_stop_price))
                self._sell_stop_price = None
        elif buy_hit:
            self._fill_stop(OrderSide.BUY, float(self._buy_stop_price))
            self._buy_stop_price = None
        elif sell_hit:
            self._fill_stop(OrderSide.SELL, float(self._sell_stop_price))
            self._sell_stop_price = None

    def _fill_stop(self, side: OrderSide, trigger_price: float) -> None:
        target = 1 if side == OrderSide.BUY else -1
        current = self._current_side()
        if current == target:
            return
        if current != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._clear_brackets()
            self._pending_reversal = target
            self._pending_price = trigger_price
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(target, trigger_price)

    def on_position_closed(self, event) -> None:
        target = self._pending_reversal
        price = self._pending_price
        if target == 0 or self._exit_pending or price is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._pending_price = None
        self._submit_entry(target, price)

    def _arm_brackets(self, price: float, *, is_long: bool) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        trail = float(self.config.trail_pct)
        self._bracket_side = 1 if is_long else -1
        self._entry_price = price
        self._high_water = price
        self._low_water = price
        if is_long:
            self._stop_price = price * (1.0 - sl)
            self._take_profit_price = price * (1.0 + tp)
            self._trail_stop_price = price * (1.0 - trail) if trail > 0.0 else 0.0
        else:
            self._stop_price = price * (1.0 + sl)
            self._take_profit_price = price * (1.0 - tp)
            self._trail_stop_price = price * (1.0 + trail) if trail > 0.0 else 0.0

    def _ratchet_trail(self, *, high: float, low: float, is_long: bool) -> None:
        trail = float(self.config.trail_pct)
        if trail <= 0.0:
            return
        if is_long:
            if high > self._high_water:
                self._high_water = high
            candidate = self._high_water * (1.0 - trail)
            if candidate > self._trail_stop_price:
                self._trail_stop_price = candidate
        else:
            if low < self._low_water or self._low_water <= 0.0:
                self._low_water = low
            candidate = self._low_water * (1.0 + trail)
            if self._trail_stop_price <= 0.0 or candidate < self._trail_stop_price:
                self._trail_stop_price = candidate

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0:
            return False
        if is_long:
            if low <= self._stop_price:
                return True
            if self._take_profit_price > 0.0 and high >= self._take_profit_price:
                return True
            return self._trail_stop_price > 0.0 and low <= self._trail_stop_price
        if high >= self._stop_price:
            return True
        if self._take_profit_price > 0.0 and low <= self._take_profit_price:
            return True
        return self._trail_stop_price > 0.0 and high >= self._trail_stop_price

    def _clear_brackets(self) -> None:
        self._bracket_side = 0
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._high_water = 0.0
        self._low_water = 0.0
        self._trail_stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, target: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
                reduce_only=False,
            ),
        )
        self._arm_brackets(price, is_long=target == 1)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _quantity(self, price: float):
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
        self._pending_reversal = 0
        self._pending_price = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._buy_stop_price = None
        self._sell_stop_price = None
        self._clear_brackets()
        self._exit_pending = False
        self._pending_reversal = 0
        self._pending_price = None
