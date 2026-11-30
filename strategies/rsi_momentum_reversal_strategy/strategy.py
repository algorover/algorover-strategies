from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _select_entry(
    *,
    crsi: float,
    fast_rsi: float,
    limit: float,
    bar_color: int,
    body_ok: bool,
    position_side: int,
    close: float,
    average_entry: float | None,
    use_crsi: bool,
    use_fast_rsi: bool,
    combined_mode: bool,
    allow_long: bool,
    allow_short: bool,
) -> int:
    """Return 1 for long, -1 for short, and 0 when no entry is valid."""
    can_add_long = position_side == 0 or (
        average_entry is not None and close < average_entry
    )
    can_add_short = position_side == 0 or (
        average_entry is not None and close > average_entry
    )
    long_crsi = bar_color == -1 and can_add_long and crsi < limit and body_ok and use_crsi
    long_fast = (
        bar_color == -1 and can_add_long and fast_rsi < limit and body_ok and use_fast_rsi
    )
    short_crsi = (
        bar_color == 1
        and can_add_short
        and crsi > 100.0 - limit
        and body_ok
        and use_crsi
    )
    short_fast = (
        bar_color == 1
        and can_add_short
        and fast_rsi > 100.0 - limit
        and body_ok
        and use_fast_rsi
    )
    long_signal = long_crsi and long_fast if combined_mode else long_crsi or long_fast
    short_signal = short_crsi and short_fast if combined_mode else short_crsi or short_fast
    if long_signal and allow_long:
        return 1
    if short_signal and allow_short:
        return -1
    return 0


class RsiMomentumReversalStrategyConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_limit: PositiveFloat = 25.0
    notional_fraction: PositiveFloat = 1.0
    allow_long: bool = True
    allow_short: bool = True
    use_martingale: bool = False
    use_crsi: bool = True
    use_fast_rsi: bool = True
    combined_mode: bool = True
    use_body_filter: bool = True
    use_color_filter: bool = True
    warmup_days: PositiveInt = 7


class RsiMomentumReversalStrategy(Strategy):
    """Connors RSI and fast RSI reversal strategy on hourly bars.

    The source intentionally buys bearish candles and sells bullish candles.
    A qualifying opposite-color body exits the current position. Repeated entry
    signals may add at a worse price, up to the source pyramiding limit of ten.
    """

    def __init__(self, config: RsiMomentumReversalStrategyConfig) -> None:
        super().__init__(config)
        if config.rsi_limit > 100.0:
            raise ValueError("rsi_limit must be <= 100")
        if config.notional_fraction > 100.0:
            raise ValueError("notional_fraction must be <= 100")
        self.instrument: Instrument | None = None
        self._close_rsi = RelativeStrengthIndex(3, ma_type=MovingAverageType.WILDER)
        self._streak_rsi = RelativeStrengthIndex(2, ma_type=MovingAverageType.WILDER)
        self._fast_rsi = RelativeStrengthIndex(7, ma_type=MovingAverageType.WILDER)
        self._previous_close: float | None = None
        self._streak = 0.0
        self._previous_rocs: deque[float] = deque(maxlen=99)
        self._bodies: deque[float] = deque(maxlen=10)
        self._average_entry: float | None = None
        self._entry_count = 0
        self._entry_quantity = None
        self._multiplier = 1.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        values = self._update_indicators(bar)
        if values is None or self._has_pending():
            return
        crsi, fast_rsi, body_ok, bar_color = values
        close = bar.close.as_double()
        position_side = self._position_side()

        should_exit = body_ok and (
            (position_side > 0 and bar_color == 1)
            or (position_side < 0 and bar_color == -1)
        )
        if should_exit:
            self._record_exit(close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_position_state()
            return

        entry_side = _select_entry(
            crsi=crsi,
            fast_rsi=fast_rsi,
            limit=float(self.config.rsi_limit),
            bar_color=bar_color if self.config.use_color_filter else -1,
            body_ok=body_ok,
            position_side=position_side,
            close=close,
            average_entry=self._average_entry,
            use_crsi=self.config.use_crsi,
            use_fast_rsi=self.config.use_fast_rsi,
            combined_mode=self.config.combined_mode,
            allow_long=self.config.allow_long,
            allow_short=self.config.allow_short,
        )
        if not self.config.use_color_filter:
            entry_side = self._entry_without_color(
                crsi, fast_rsi, body_ok, position_side, close
            )
        if entry_side == 0:
            return
        if position_side != 0 and position_side != entry_side:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._average_entry = None
            self._entry_count = 0
        if self._entry_count < 10:
            self._enter(OrderSide.BUY if entry_side > 0 else OrderSide.SELL, close)

    def _entry_without_color(
        self,
        crsi: float,
        fast_rsi: float,
        body_ok: bool,
        position_side: int,
        close: float,
    ) -> int:
        for color in (-1, 1):
            selected = _select_entry(
                crsi=crsi,
                fast_rsi=fast_rsi,
                limit=float(self.config.rsi_limit),
                bar_color=color,
                body_ok=body_ok,
                position_side=position_side,
                close=close,
                average_entry=self._average_entry,
                use_crsi=self.config.use_crsi,
                use_fast_rsi=self.config.use_fast_rsi,
                combined_mode=self.config.combined_mode,
                allow_long=self.config.allow_long,
                allow_short=self.config.allow_short,
            )
            if selected != 0:
                return selected
        return 0

    def _update_indicators(self, bar: Bar) -> tuple[float, float, bool, int] | None:
        open_price = bar.open.as_double()
        close = bar.close.as_double()
        body = abs(close - open_price)
        self._bodies.append(body)
        bar_color = 1 if close > open_price else -1 if close < open_price else 0

        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        if change > 0.0:
            self._streak = self._streak + 1.0 if self._streak > 0.0 else 1.0
        elif change < 0.0:
            self._streak = self._streak - 1.0 if self._streak < 0.0 else -1.0
        else:
            self._streak = 0.0
        roc = close / self._previous_close - 1.0
        self._close_rsi.update_raw(close)
        self._streak_rsi.update_raw(self._streak)
        self._fast_rsi.update_raw(close)
        ready = (
            self._close_rsi.initialized
            and self._streak_rsi.initialized
            and self._fast_rsi.initialized
            and len(self._previous_rocs) == 99
            and len(self._bodies) == 10
        )
        rank_count = sum(previous < roc for previous in self._previous_rocs)
        self._previous_rocs.append(roc)
        self._previous_close = close
        if not ready:
            return None
        crsi = (
            float(self._close_rsi.value)
            + float(self._streak_rsi.value)
            + float(rank_count)
        ) / 3.0
        average_body = sum(self._bodies) / len(self._bodies)
        body_ok = not self.config.use_body_filter or body > average_body / 3.0
        return crsi, float(self._fast_rsi.value), body_ok, bar_color

    def _position_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _record_exit(self, close: float) -> None:
        if not self.config.use_martingale or self._average_entry is None:
            self._multiplier = 1.0
            return
        side = self._position_side()
        profitable = (side > 0 and close > self._average_entry) or (
            side < 0 and close < self._average_entry
        )
        self._multiplier = 1.0 if profitable else self._multiplier * 2.0

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._entry_quantity or self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        previous_count = self._entry_count
        self._entry_count += 1
        self._average_entry = (
            price
            if self._average_entry is None
            else (self._average_entry * previous_count + price) / self._entry_count
        )
        self._entry_quantity = quantity

    def _quantity(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = (
            balance.as_double()
            * float(self.config.notional_fraction)
            * self._multiplier
            / (price * float(self.instrument.multiplier))
        )
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _clear_position_state(self) -> None:
        self._average_entry = None
        self._entry_count = 0
        self._entry_quantity = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._close_rsi.reset()
        self._streak_rsi.reset()
        self._fast_rsi.reset()
        self._previous_close = None
        self._streak = 0.0
        self._previous_rocs.clear()
        self._bodies.clear()
        self._multiplier = 1.0
        self._clear_position_state()
