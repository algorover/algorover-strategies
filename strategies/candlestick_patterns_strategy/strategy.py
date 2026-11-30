from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class CandlestickPatternsStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ candlestick-pattern strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    on_engulfing: bool = True
    on_harami: bool = True
    on_piercing_line: bool = True
    on_morning_star: bool = True
    on_belt_hold: bool = True
    on_three_white_soldiers: bool = True
    on_three_stars_in_the_south: bool = True
    on_stick_sandwich: bool = True
    on_meeting_line: bool = True
    on_kicking: bool = True
    on_ladder_bottom: bool = True
    stop_loss_ticks: int = 70
    take_profit_ticks: int = 1000
    trailing_stop_ticks: int = 30
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1


class CandlestickPatternsStrategy(Strategy):
    """Trade the enabled FMZ candlestick patterns on completed bars.

    Bullish patterns open or reverse to long, while bearish patterns open or
    reverse to short. Risk distances retain the source meaning of instrument
    ticks. A zero risk value disables that individual exit.
    """

    def __init__(self, config: CandlestickPatternsStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._bars: deque[Bar] = deque(maxlen=5)
        self._entry_price: float | None = None
        self._favorable_price: float | None = None
        self._pending_entry_side: OrderSide | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    @staticmethod
    def _pattern_signals(
        opens: list[float],
        highs: list[float],
        lows: list[float],
        closes: list[float],
        enabled: tuple[bool, ...],
    ) -> tuple[bool, bool]:
        """Return ``(bullish, bearish)`` for five bars, oldest to newest."""
        o0, o1, o2, o3, o4 = reversed(opens)
        h0, h1, h2, h3, h4 = reversed(highs)
        l0, l1, l2, l3, l4 = reversed(lows)
        c0, c1, c2, c3, c4 = reversed(closes)
        (
            engulfing_on,
            harami_on,
            piercing_on,
            star_on,
            belt_on,
            soldiers_on,
            south_on,
            sandwich_on,
            meeting_on,
            kicking_on,
            ladder_on,
        ) = enabled

        bullish_engulfing = engulfing_on and h0 > h1 and l0 < l1 and o0 < o1 and c0 > c1 and c0 > o0 and c1 < c2 and c0 > o1
        bearish_engulfing = engulfing_on and h0 > h1 and l0 < l1 and o0 > o1 and c0 < c1 and c0 < o0 and c1 > c2 and c0 < o1
        bullish_harami = harami_on and o1 > c1 and c1 < c2 and c1 < o0 < o1 and c1 < c0 < o1 and h0 < h1 and l0 > l1 and c0 >= o0
        bearish_harami = harami_on and o1 < c1 and c1 > c2 and o1 < o0 < c1 and o1 < c0 < c1 and h0 < h1 and l0 > l1 and c0 <= o0
        piercing_line = piercing_on and c2 > c1 and o0 < l1 and c0 > (o1 + c1) / 2.0 and c0 < o1
        dark_cloud_cover = piercing_on and c2 < c1 and o0 > h1 and c0 < (o1 + c1) / 2.0 and c0 > o1
        morning_star = star_on and c3 > c2 and c2 < o2 and o1 < c2 and c1 < c2 and o0 > o1 and o0 > c1 and c0 > c2 and o2 - c2 > c0 - o0
        evening_star = star_on and c3 < c2 and c2 > o2 and o1 > c2 and c1 > c2 and o0 < o1 and o0 < c1 and c0 < c2 and c2 - o2 > o0 - c0
        bullish_belt = belt_on and c1 < o1 and l1 > o0 and c1 > o0 and o0 == l0 and c0 > (c0 + o0) / 2.0
        bearish_belt = belt_on and c1 > o1 and h1 < o0 and c1 < o0 and o0 == h0 and c0 < (c0 + o0) / 2.0
        white_soldiers = soldiers_on and c3 < o3 and o2 < c3 and c2 > (c2 + o2) / 2.0 and o2 < o1 < c2 and c1 > (c1 + o1) / 2.0 and o1 < o0 < c1 and c0 > (c0 + o0) / 2.0 and h1 > h2 and h0 > h1
        black_crows = soldiers_on and c3 > o3 and o2 > c3 and c2 < (c2 + o2) / 2.0 and c2 < o1 < o2 and c1 < (c1 + o1) / 2.0 and c1 < o0 < o1 and c0 < (c0 + o0) / 2.0 and l1 < l2 and l0 < l1
        south = south_on and o3 > c3 and o2 > c2 and o2 == h2 and o2 > o1 > c2 and l1 > l2 and o1 == h1 and o1 > c1 and o1 > o0 > c1 and o0 == h0 and c0 == l0 and c0 >= l1
        sandwich = sandwich_on and o2 > c2 and c2 < o1 < c1 and o0 > c1 and o0 > c0 and c0 == c2
        bullish_meeting = meeting_on and o2 > c2 and o1 > c1 and c1 == c0 and o0 < c0 and o1 >= h0
        bearish_meeting = meeting_on and o2 < c2 and o1 < c1 and c1 == c0 and o0 > c0 and o1 <= l0
        bullish_kicking = kicking_on and o1 > c1 and o1 == h1 and c1 == l1 and o0 > o1 and o0 == l0 and c0 == h0 and c0 - o0 > o1 - c1
        bearish_kicking = kicking_on and o1 < c1 and o1 == l1 and c1 == h1 and o0 < o1 and o0 == h0 and c0 == l0 and o0 - c0 > c1 - o1
        ladder = ladder_on and o4 > c4 and o3 > c3 and o3 < o4 and o2 > c2 and o2 < o3 and o1 > c1 and o1 < o2 and o0 < c0 and o0 > o1 and l4 > l3 > l2 > l1

        bullish = any((bullish_engulfing, bullish_harami, piercing_line, morning_star, bullish_belt, white_soldiers, south, sandwich, bullish_meeting, bullish_kicking, ladder))
        bearish = any((bearish_engulfing, bearish_harami, dark_cloud_cover, evening_star, bearish_belt, black_crows, bearish_meeting, bearish_kicking))
        return bullish, bearish

    @staticmethod
    def _risk_levels(
        side: OrderSide,
        entry_price: float,
        favorable_price: float,
        tick_size: float,
        stop_loss_ticks: int,
        take_profit_ticks: int,
        trailing_stop_ticks: int,
    ) -> tuple[float | None, float | None, float | None]:
        """Return fixed-stop, take-profit, and trailing-stop prices."""
        sign = 1.0 if side == OrderSide.BUY else -1.0
        stop = entry_price - sign * stop_loss_ticks * tick_size if stop_loss_ticks >= 1 else None
        target = entry_price + sign * take_profit_ticks * tick_size if take_profit_ticks >= 1 else None
        trailing = favorable_price - sign * trailing_stop_ticks * tick_size if trailing_stop_ticks >= 1 else None
        return stop, target, trailing

    def _enabled_patterns(self) -> tuple[bool, ...]:
        return (
            self.config.on_engulfing,
            self.config.on_harami,
            self.config.on_piercing_line,
            self.config.on_morning_star,
            self.config.on_belt_hold,
            self.config.on_three_white_soldiers,
            self.config.on_three_stars_in_the_south,
            self.config.on_stick_sandwich,
            self.config.on_meeting_line,
            self.config.on_kicking,
            self.config.on_ladder_bottom,
        )

    def on_bar(self, bar: Bar) -> None:
        self._last_price = bar.close.as_double()
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        bars = [*self._bars, bar]
        self._bars.append(bar)
        if len(bars) < 5:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self._risk_exit_triggered(bar):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = None
            self._favorable_price = None
            return

        recent = bars[-5:]
        bullish, bearish = self._pattern_signals(
            [item.open.as_double() for item in recent],
            [item.high.as_double() for item in recent],
            [item.low.as_double() for item in recent],
            [item.close.as_double() for item in recent],
            self._enabled_patterns(),
        )
        # The source submits its short entry after its long entry. Therefore,
        # the short direction wins when both pattern groups match one bar.
        if bearish:
            self._reverse_position(OrderSide.SELL)
        elif bullish:
            self._reverse_position(OrderSide.BUY)

    def _risk_exit_triggered(self, bar: Bar) -> bool:
        if self._entry_price is None or self._pending_entry_side is None or self.instrument is None:
            return False
        side = self._pending_entry_side
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._favorable_price is None:
            self._favorable_price = self._entry_price
        if side == OrderSide.BUY:
            self._favorable_price = max(self._favorable_price, high)
        else:
            self._favorable_price = min(self._favorable_price, low)
        stop, target, trailing = self._risk_levels(
            side,
            self._entry_price,
            self._favorable_price,
            self.instrument.price_increment.as_double(),
            self.config.stop_loss_ticks,
            self.config.take_profit_ticks,
            self.config.trailing_stop_ticks,
        )
        if side == OrderSide.BUY:
            return (stop is not None and low <= stop) or (target is not None and high >= target) or (trailing is not None and low <= trailing)
        return (stop is not None and high >= stop) or (target is not None and low <= target) or (trailing is not None and high >= trailing)

    def _reverse_position(self, side: OrderSide) -> None:
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        quantity = self._managed_quantity(self._last_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.instrument.id,
            order_side=side,
            quantity=quantity,
        )
        self._pending_entry_side = side
        self.submit_order(order)

    def on_order_filled(self, event) -> None:
        if self._pending_entry_side is not None and event.order_side == self._pending_entry_side:
            self._entry_price = event.last_px.as_double()
            self._favorable_price = self._entry_price

    def _managed_quantity(self, price: float):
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
                strategy_slug="candlestick-patterns-strategy", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="candlestick-patterns-strategy", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

        return True
