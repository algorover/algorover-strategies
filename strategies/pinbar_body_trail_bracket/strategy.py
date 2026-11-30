from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _is_bearish_pinbar(open_: float, high: float, low: float, close: float, candle: float) -> bool:
    lower30 = low + candle * 0.30
    hl2 = (high + low) / 2.0
    con1 = close < hl2 and open_ < hl2
    con2 = close < lower30 and open_ < lower30
    return con1 and con2


def _is_bullish_pinbar(open_: float, high: float, low: float, close: float, candle: float) -> bool:
    upper30 = high - candle * 0.30
    hl2 = (high + low) / 2.0
    con1 = close > hl2 and open_ > hl2
    con2 = close > upper30 and open_ > upper30
    return con1 and con2


STRATEGY_SLUG = "pinbar-body-trail-bracket"


class PinbarBodyTrailBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    profit_multiplier: PositiveFloat = 2.0
    loss_multiplier: PositiveFloat = 1.0
    use_trailing_stop: bool = True
    close_on_opposite: bool = False
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PinbarBodyTrailBracket(Strategy):
    """Pinbar entries with signal-candle range brackets and optional trail.

    FMZ index 4573 (形态识别吊颈线交易策略Pattern-Recognition-Pinbar-Trading-Strategy.md).
    Bullish pinbar (body in upper half, open/close in upper 30%, low < prior low)
    enters long only when flat; bearish pinbar is the short mirror. Take-profit
    is ``profit_multiplier`` times the entry-bar range from average fill; stop is
    entry-bar extreme scaled by the derived loss percent. Trailing (default on)
    uses Pine ``trail_price`` at the take-profit level with no ``trail_offset``:
    once price reaches that level the stop ratchets to it. Opposite-signal close
    is off by default. Source ``period: 5m`` → ``5-MINUTE-LAST-EXTERNAL``.
    Managed ``order_fraction`` replaces ``percent_of_equity`` 100.

    Changelog 2026-08-19: initial port.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate, added percent
    stop from the actual average entry, and an exit latch for stop and bracket exits.
    """

    def __init__(self, config: PinbarBodyTrailBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._entry_high = 0.0
        self._entry_low = 0.0
        self._entry_range = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_activate = 0.0
        self._trail_armed = False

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
        long_sig, short_sig = self._advance(bar, trade=True)
        # Added percent stop from the actual average entry (restart-safe) and exit latch.
        if self._risk_exit(bar):
            self._clear_brackets()
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._refresh_brackets(is_long=is_long)
            if self._bracket_hit(high, low, is_long=is_long):
                # Source bracket exit: latch until actually flat with nothing pending.
                self._clear_brackets()
                self._latch_exit(True)
                return

        if self.config.close_on_opposite and ((is_long and short_sig) or (is_short and long_sig)):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            return

        if self._has_pending():
            return

        flat = not is_long and not is_short
        if long_sig and self.config.allow_long and flat:
            self._arm_entry_candle(bar)
            self._enter(OrderSide.BUY, close)
        elif short_sig and self.config.allow_short and flat:
            self._arm_entry_candle(bar)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        candle = abs(high - low)
        prev_high = self._prev_high
        prev_low = self._prev_low
        self._prev_high = high
        self._prev_low = low
        if prev_high is None or prev_low is None:
            return False, False
        if not trade:
            return False, False
        long_sig = _is_bullish_pinbar(open_, high, low, close, candle) and low < prev_low
        short_sig = _is_bearish_pinbar(open_, high, low, close, candle) and high > prev_high
        return long_sig, short_sig

    def _arm_entry_candle(self, bar: Bar) -> None:
        self._entry_high = bar.high.as_double()
        self._entry_low = bar.low.as_double()
        self._entry_range = abs(self._entry_high - self._entry_low)
        self._trail_armed = False

    def _refresh_brackets(self, *, is_long: bool) -> None:
        pos = self._open_position()
        if pos is None or self._entry_range <= 0.0:
            return
        avg = float(pos.avg_px_open)
        profit_mult = float(self.config.profit_multiplier)
        loss_mult = float(self.config.loss_multiplier)
        if is_long:
            take = avg + self._entry_range * profit_mult
            if avg <= 0.0:
                return
            profit_pct = take / avg - 1.0
            loss_pct = (profit_pct / profit_mult) * loss_mult
            stop = self._entry_low * (1.0 - loss_pct)
            self._take_profit_price = take
            self._trail_activate = take
            self._stop_price = stop
            if self.config.use_trailing_stop and self._trail_armed:
                self._stop_price = max(self._stop_price, self._trail_activate)
        else:
            take = avg - self._entry_range * profit_mult
            if take <= 0.0 or avg <= 0.0:
                return
            profit_pct = avg / take - 1.0
            loss_pct = (profit_pct / profit_mult) * loss_mult
            stop = self._entry_high * (1.0 + loss_pct)
            self._take_profit_price = take
            self._trail_activate = take
            self._stop_price = stop
            if self.config.use_trailing_stop and self._trail_armed:
                if self._trail_activate > 0.0:
                    self._stop_price = min(self._stop_price, self._trail_activate)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0:
            return False
        if is_long:
            if self.config.use_trailing_stop:
                if (not self._trail_armed) and self._trail_activate > 0.0 and high >= self._trail_activate:
                    self._trail_armed = True
                    self._stop_price = max(self._stop_price, self._trail_activate)
                return low <= self._stop_price
            return low <= self._stop_price or (
                self._take_profit_price > 0.0 and high >= self._take_profit_price
            )
        if self.config.use_trailing_stop:
            if (not self._trail_armed) and self._trail_activate > 0.0 and low <= self._trail_activate:
                self._trail_armed = True
                if self._trail_activate > 0.0:
                    self._stop_price = min(self._stop_price, self._trail_activate)
            return high >= self._stop_price
        return high >= self._stop_price or (
            self._take_profit_price > 0.0 and low <= self._take_profit_price
        )

    def _open_position(self):
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        return positions[0] if positions else None

    def _clear_brackets(self) -> None:
        self._entry_high = 0.0
        self._entry_low = 0.0
        self._entry_range = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_activate = 0.0
        self._trail_armed = False

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._prev_high = None
        self._prev_low = None
        self._clear_brackets()
