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


STRATEGY_SLUG = "supertrend-hl2-pct-bracket-flip"


class _Hl2Supertrend:
    """Pine SuperTrend variant using hl2 source and inverted band labels."""

    def __init__(self, atr_period: int, multiplier: float) -> None:
        self.atr_period = atr_period
        self.multiplier = multiplier
        self._prev_close: float | None = None
        self._atr: float | None = None
        self._tr_pending: list[float] = []
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self.trend = 1
        self._prev_trend = 1

    def update(self, high: float, low: float, close: float) -> tuple[int, bool, bool]:
        src = (high + low) / 2.0
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        prev_close = self._prev_close
        self._prev_close = close

        if self._atr is None:
            self._tr_pending.append(tr)
            if len(self._tr_pending) < self.atr_period:
                return self.trend, False, False
            self._atr = sum(self._tr_pending) / self.atr_period
        else:
            self._atr = (self._atr * (self.atr_period - 1) + tr) / self.atr_period

        upper = src - self.multiplier * self._atr
        lower = src + self.multiplier * self._atr
        prev_upper = self._prev_upper if self._prev_upper is not None else upper
        prev_lower = self._prev_lower if self._prev_lower is not None else lower

        if prev_close is not None:
            if prev_close > prev_upper:
                upper = max(upper, prev_upper)
            if prev_close < prev_lower:
                lower = min(lower, prev_lower)

        self._prev_upper = upper
        self._prev_lower = lower
        self._prev_trend = self.trend
        if close > prev_lower:
            self.trend = 1
        elif close < prev_upper:
            self.trend = -1

        buy_signal = self.trend == 1 and self._prev_trend == -1
        sell_signal = self.trend == -1 and self._prev_trend == 1
        return self.trend, buy_signal, sell_signal

    @property
    def initialized(self) -> bool:
        return self._atr is not None


class SupertrendHl2PctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 2.5
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendHl2PctBracketFlip(Strategy):
    """HL2 SuperTrend flip with percent take-profit and stop-loss brackets.

    FMZ index 5733 (高级多功能SuperTrend趋势跟踪策略与自动止盈止损系统-Advanced-
    Multi-functional-SuperTrend-Trend-Following-Strategy-with-Automated-Take-Profit-
    and-Stop-Loss-System.md). Entries on trend flip (``buySignal``/``sellSignal``);
    offset-entry labels are display-only. Brackets at 2.5% TP / 1% SL from entry close.
    Source ``period: 3d`` → ``3-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. Bracket exits cancel open orders and close reduce-only, latched
    until flat with nothing pending. After a restart an open position without bracket
    state gets its brackets rebuilt from the actual average fill (``avg_px_open``).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart bracket rebuild.
    """

    def __init__(self, config: SupertrendHl2PctBracketFlipConfig) -> None:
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
        self.signal_bar_type = config.bar_type
        self._supertrend = _Hl2Supertrend(int(config.atr_period), float(config.atr_multiplier))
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        bracket_hit = (
            in_position
            and not self._exit_pending
            and self._bracket_hit(long=is_long, high=high, low=low)
        )
        buy_sig, sell_sig = self._advance(bar, trade=True)
        if self._exit_pending or bracket_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending() or (not buy_sig and not sell_sig):
            return
        if buy_sig and not is_long:
            entry = (OrderSide.BUY, close)
        elif sell_sig and not is_short:
            entry = (OrderSide.SELL, close)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(*entry)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _open(self, side: OrderSide, close: float) -> None:
        if self._enter(side, close):
            self._set_brackets(entry=close, long=side == OrderSide.BUY)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        _, buy_sig, sell_sig = self._supertrend.update(high, low, close)
        if not trade or not self._supertrend.initialized:
            return False, False
        return buy_sig, sell_sig

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        tp_frac = float(self.config.take_profit_pct) / 100.0
        sl_frac = float(self.config.stop_loss_pct) / 100.0
        if long:
            self._take_profit_price = entry * (1.0 + tp_frac)
            self._stop_price = entry * (1.0 - sl_frac)
        else:
            self._take_profit_price = entry * (1.0 - tp_frac)
            self._stop_price = entry * (1.0 + sl_frac)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Open position without bracket state (e.g. after a restart): rebuild the
            # percent brackets from the actual average fill, or exit if none exists.
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not positions or float(positions[0].avg_px_open) <= 0.0:
                return True
            self._set_brackets(entry=float(positions[0].avg_px_open), long=long)
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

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
        self._supertrend = _Hl2Supertrend(
            int(self.config.atr_period),
            float(self.config.atr_multiplier),
        )
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
