from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "donchian-slope-sr-flip"


def _pct_stop_hit(avg_entry: float | None, high: float, low: float, pct: float, *, is_long: bool) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class DonchianSlopeSrFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    donchian_length: PositiveInt = 60
    atr_period: PositiveInt = 14
    atr_mult_upper: PositiveFloat = 1.0
    atr_mult_lower: PositiveFloat = 1.0
    slope_mult: PositiveFloat = 0.03
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DonchianSlopeSrFlip(Strategy):
    """Donchian breakout spawns decaying slope lines; trade line/mid breaks.

    FMZ index 3302 (Trend-Following-Strategy-Based-on-Dynamic-Support-and-Resistance.md).
    Executable Pine: after Donchian break, pivot high/low seeds ``ph_M_Line`` /
    ``pl_M_Line`` that ratchet by ``atr_band_height * slope_mult``; long on
    ``crossover(close, ph_M_Line)``; exit long on ``crossunder(close, pl_M_Line)``
    or ``crossunder(close, donchian_mid[1])``; short mirror when ``Short Mode On``.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    Review 2026-08-14: Donchian window includes current bar (``ta.highest(high, n)``).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry (which on the same bar also fires the
    open side's line/mid exit) closes reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders; it never
    opens while the old side is live. The source exits depend on line/mid crosses that
    need not sit below the entry, so the added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing, no
    entries) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DonchianSlopeSrFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.donchian_length)
        self._highs: deque[float] = deque(maxlen=length + 2)
        self._lows: deque[float] = deque(maxlen=length + 2)
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._prev_donchian_long_tr = False
        self._prev_donchian_short_tr = False
        self._prev_donchian_top: float | None = None
        self._prev_donchian_bot: float | None = None
        self._prev_donchian_mid: float | None = None
        self._prev_atr_upper: float | None = None
        self._prev_atr_lower: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._ph_line: float | None = None
        self._pl_line: float | None = None
        self._ph_avg: float = 0.0
        self._pl_avg: float = 0.0
        self._prev_close: float | None = None
        self._prev_ph_line: float | None = None
        self._prev_pl_line: float | None = None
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        long_entry, long_exit, short_entry, short_exit = signals
        close = bar.close.as_double()
        closing = False
        if is_long and long_exit:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
            closing = True
        if is_short and short_exit:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False
            closing = True

        if long_entry and not is_long:
            side = OrderSide.BUY
        elif self.config.allow_short and short_entry and not is_short:
            side = OrderSide.SELL
        else:
            return
        if is_long or is_short or closing:
            # Close the opposite position first; open only once actually flat.
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._deferred_entry = (side, close)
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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        # A net position without a strategy position record fails closed.
        avg = float(positions[0].avg_px_open) if positions else None
        return _pct_stop_hit(avg, high, low, float(self.config.stop_loss_pct), is_long=is_long)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_ph = self._prev_ph_line
        prev_pl = self._prev_pl_line

        self._atr.handle_bar(bar)
        self._highs.append(high)
        self._lows.append(low)

        length = int(self.config.donchian_length)
        if len(self._highs) < length or not self._atr.initialized:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return None

        highs = list(self._highs)
        lows = list(self._lows)
        donchian_top = max(highs[-length:])
        donchian_bot = min(lows[-length:])
        donchian_mid = (donchian_top + donchian_bot) / 2.0

        atr_upper = close + float(self.config.atr_mult_upper) * float(self._atr.value)
        atr_lower = close - float(self.config.atr_mult_lower) * float(self._atr.value)

        donchian_long_tr = False
        donchian_short_tr = False
        if self._prev_donchian_top is not None and high > self._prev_donchian_top:
            donchian_long_tr = True
            if self._prev_atr_upper is not None and self._prev_atr_lower is not None:
                self._ph_avg = (self._prev_atr_upper - self._prev_atr_lower) * float(self.config.slope_mult)
        if self._prev_donchian_bot is not None and low < self._prev_donchian_bot:
            donchian_short_tr = True
            if self._prev_atr_upper is not None and self._prev_atr_lower is not None:
                self._pl_avg = (self._prev_atr_upper - self._prev_atr_lower) * float(self.config.slope_mult)

        ph_pivot = (
            self._prev_donchian_long_tr
            and self._prev_donchian_top is not None
            and high < self._prev_donchian_top
            and self._prev_high is not None
        )
        pl_pivot = (
            self._prev_donchian_short_tr
            and self._prev_donchian_bot is not None
            and low > self._prev_donchian_bot
            and self._prev_low is not None
        )

        if ph_pivot:
            self._ph_line = self._prev_high
        elif self._ph_line is not None:
            self._ph_line = self._ph_line - self._ph_avg

        if pl_pivot:
            self._pl_line = self._prev_low
        elif self._pl_line is not None:
            self._pl_line = self._pl_line + self._pl_avg

        if self._prev_donchian_bot is not None and self._ph_line is not None:
            if self._prev_donchian_bot > self._ph_line:
                self._ph_line = None
        if self._prev_donchian_top is not None and self._pl_line is not None:
            if self._prev_donchian_top < self._pl_line:
                self._pl_line = None

        long_entry = long_exit = short_entry = short_exit = False
        if trade and prev_close is not None:
            if prev_ph is not None and self._ph_line is not None:
                long_entry = crossed_over(prev_close, prev_ph, close, self._ph_line)
            if prev_pl is not None and self._pl_line is not None:
                long_exit = crossed_under(prev_close, prev_pl, close, self._pl_line)
                short_entry = crossed_under(prev_close, prev_pl, close, self._pl_line)
            if self._prev_donchian_mid is not None:
                prev_mid = self._prev_donchian_mid
                long_exit = long_exit or crossed_under(prev_close, prev_mid, close, prev_mid)
            if prev_ph is not None and self._ph_line is not None:
                short_exit = crossed_over(prev_close, prev_ph, close, self._ph_line)
            if self._prev_donchian_mid is not None:
                prev_mid = self._prev_donchian_mid
                short_exit = short_exit or crossed_over(prev_close, prev_mid, close, prev_mid)

        self._prev_donchian_long_tr = donchian_long_tr
        self._prev_donchian_short_tr = donchian_short_tr
        self._prev_donchian_top = donchian_top
        self._prev_donchian_bot = donchian_bot
        self._prev_donchian_mid = donchian_mid
        self._prev_atr_upper = atr_upper
        self._prev_atr_lower = atr_lower
        self._prev_high = high
        self._prev_low = low
        self._prev_ph_line = self._ph_line
        self._prev_pl_line = self._pl_line
        self._prev_close = close

        if not trade:
            return None
        return long_entry, long_exit, short_entry, short_exit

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
        self._highs.clear()
        self._lows.clear()
        self._atr.reset()
        self._prev_donchian_long_tr = False
        self._prev_donchian_short_tr = False
        self._prev_donchian_top = None
        self._prev_donchian_bot = None
        self._prev_donchian_mid = None
        self._prev_atr_upper = None
        self._prev_atr_lower = None
        self._prev_high = None
        self._prev_low = None
        self._ph_line = None
        self._pl_line = None
        self._ph_avg = 0.0
        self._pl_avg = 0.0
        self._prev_close = None
        self._prev_ph_line = None
        self._prev_pl_line = None
