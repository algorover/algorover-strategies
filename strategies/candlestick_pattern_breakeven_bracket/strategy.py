from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from strategies.candlestick_pattern_breakeven_bracket.patterns import OhlcBar, detect_signals


@dataclass(frozen=True)
class _PendingEntry:
    side: OrderSide
    stop_price: float


class CandlestickPatternBreakevenBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    stop_loss_ticks: PositiveInt = 10
    take_profit_ticks: PositiveInt = 100
    breakeven_margin_ticks: PositiveInt = 10
    price_indent_ticks: PositiveInt = 5
    use_ma_filter: bool = False
    ma_period: PositiveInt = 50
    notional_fraction: PositiveFloat = 0.3
    warmup_days: PositiveInt = 60


class CandlestickPatternBreakevenBracket(Strategy):
    """Candlestick pattern stop-entry with breakeven stop and tick take profit.

    FMZ index 3399 — 基于形态的蜡烛图策略Candlestick-Patterns-Based-Strategy.md.
    Executable Pine lists engulfing/harami/piercing/stars/belt-hold/soldiers/etc.;
    entries use stop at ``high + indent`` / ``low - indent`` (approximated with
    pending breakout fill). Brackets use instrument tick multiples matching Pine
    ``inpsl``/``inptp``/``inpbm``/``inpindent``; breakeven stop ratchets to entry
    after margin. Opposite pattern or ``strategy.close`` flattens. Optional SMA
    filter default off. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Session ``0000-0000`` treated as always open.

    Changelog:
    - 2026-08-14: Bracket/opposite-signal exits run before pending-order gate; breakeven
      margin uses bar close (not hl2) to match Pine ``close[0]``.
    """

    def __init__(self, config: CandlestickPatternBreakevenBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars: deque[OhlcBar] = deque(maxlen=6)
        self._ma = SimpleMovingAverage(int(config.ma_period))
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._breakeven_active = False
        self._pending: _PendingEntry | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            self.clock.utc_now() - timedelta(days=self.config.warmup_days),
            None,
            0,
            None,
            None,
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    # WebStorm models Cython's cpdef void return differently from Python None.
    # noinspection PyMethodOverriding
    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal_up, signal_down = self._advance(bar, trade=True)

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        if is_long or is_short:
            if (is_long and signal_down) or (is_short and signal_up):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False
            elif self._bracket_hit(close, high, low, is_long=is_long, is_short=is_short):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False

        if self._pending is not None and not is_long and not is_short:
            pending = self._pending
            filled = (
                pending.side == OrderSide.BUY and high >= pending.stop_price
            ) or (pending.side == OrderSide.SELL and low <= pending.stop_price)
            if filled:
                self._enter(pending.side, close)
                self._pending = None
            elif (pending.side == OrderSide.BUY and signal_down) or (
                pending.side == OrderSide.SELL and signal_up
            ):
                self._pending = None

        if self._has_pending():
            return

        if not is_long and not is_short and self._pending is None:
            if signal_up and self._ma_filter_ok(signal_up=True, high=high):
                tick = self._tick()
                indent = float(self.config.price_indent_ticks) * tick
                self._pending = _PendingEntry(OrderSide.BUY, high + indent)
            elif signal_down and self._ma_filter_ok(signal_up=False, high=high):
                tick = self._tick()
                indent = float(self.config.price_indent_ticks) * tick
                self._pending = _PendingEntry(OrderSide.SELL, low - indent)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        ohlc = OhlcBar(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        self._bars.append(ohlc)
        self._ma.update_raw(ohlc.close)
        if not trade or len(self._bars) < 5:
            return False, False
        return detect_signals(
            list(self._bars),
            on_engulfing=True,
            on_harami=True,
            on_piercing=True,
            on_morning_star=True,
            on_belt_hold=True,
            on_three_soldiers=True,
            on_three_stars_south=True,
            on_stick_sandwich=True,
            on_meeting_line=True,
            on_kicking=True,
            on_ladder_bottom=True,
        )

    def _ma_filter_ok(self, *, signal_up: bool, high: float) -> bool:
        if not self.config.use_ma_filter or not self._ma.initialized:
            return True
        ma_val = self._ma.value
        if signal_up:
            return high > ma_val
        return high < ma_val

    def _tick(self) -> float:
        assert self.instrument is not None
        return float(self.instrument.price_increment)

    def _set_brackets(self, side: OrderSide, entry: float) -> None:
        tick = self._tick()
        sl = float(self.config.stop_loss_ticks) * tick
        tp = float(self.config.take_profit_ticks) * tick
        self._entry_price = entry
        self._breakeven_active = False
        if side == OrderSide.BUY:
            self._stop_price = entry - sl
            self._take_profit_price = entry + tp
        else:
            self._stop_price = entry + sl
            self._take_profit_price = entry - tp

    def _bracket_hit(
        self,
        close: float,
        high: float,
        low: float,
        *,
        is_long: bool,
        is_short: bool,
    ) -> bool:
        tick = self._tick()
        bm = float(self.config.breakeven_margin_ticks) * tick
        if is_long:
            if close > self._entry_price + bm:
                self._breakeven_active = True
                self._stop_price = max(self._stop_price, self._entry_price + tick)
            return high >= self._take_profit_price or low <= self._stop_price
        if is_short:
            if close < self._entry_price - bm:
                self._breakeven_active = True
                self._stop_price = min(self._stop_price, self._entry_price - tick)
            return low <= self._take_profit_price or high >= self._stop_price
        return False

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
        self._set_brackets(side, price)

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._breakeven_active = False
        self._pending = None

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
                strategy_slug="candlestick-pattern-breakeven-bracket", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="candlestick-pattern-breakeven-bracket", instrument_id=str(self.config.instrument_id),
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
        self.close_all_positions(self.config.instrument_id)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._ma.reset()
        self._clear_brackets()

        return True
