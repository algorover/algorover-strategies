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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "outside-bar-ema-shift-bracket"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class OutsideBarEmaShiftBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 5
    ema_slow_length: PositiveInt = 9
    ema_slow_shift: PositiveInt = 1
    take_profit_ratio: PositiveFloat = 0.5
    stop_loss_ratio: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class OutsideBarEmaShiftBracket(Strategy):
    """Outside bar with shifted EMA filter and height-based bracket exits.

    FMZ index 3544 (基于移动平均线和Outside-Bar模式的双重趋势确认交易策略-Dual-Trend-Confirmation-Trading-Strategy-Based-on-Moving-Averages-and-Outside-Bar-Pattern.md).
    Executable Pine: outside bar plus close above/below EMA(5) and shifted EMA(9);
    bracket TP/SL from bar height; manual reverse when close crosses the bar's SL level.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. ``notional_fraction`` replaces Pine sizing.

    Review 2026-08-14: bracket TP/SL and reverse closes run before pending gate; entries only gated.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). An opposite signal (or the source bar-SL reverse) closes reduce-
    only first and opens the new side only in ``on_position_closed`` once flat with nothing
    pending; brackets are seeded only for a submitted entry. The entry-fixed height stop is
    the loss exit; stop and take-profit hits latch reduce-only closes until flat with
    nothing pending. After a restart without bracket state the entry bar height is unknown,
    so the position is closed; a net position without a strategy position record is also
    closed.
    """

    def __init__(self, config: OutsideBarEmaShiftBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_ratio < 0.01:
            raise ValueError("stop_loss_ratio must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None
        self._ema_slow_hist: deque[float] = deque(maxlen=int(config.ema_slow_shift) + 1)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._deferred_height = 0.0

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

        buy, sell = self._advance(bar, trade=True)
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        height = high - low
        sl_long = close - height * float(self.config.stop_loss_ratio)
        sl_short = close + height * float(self.config.stop_loss_ratio)

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        tp_hit = in_position and not risk_hit and self._take_profit_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit or tp_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        reverse_short = is_long and close <= sl_long
        reverse_long = is_short and close >= sl_short

        if self._has_pending():
            return

        if buy:
            if is_short:
                self._flip(OrderSide.BUY, close, height)
            elif not is_long:
                self._open(OrderSide.BUY, close, height)
        elif sell:
            if is_long:
                self._flip(OrderSide.SELL, close, height)
            elif not is_short:
                self._open(OrderSide.SELL, close, height)
        elif reverse_short:
            self._flip(OrderSide.SELL, close, height)
        elif reverse_long:
            self._flip(OrderSide.BUY, close, height)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0:
            # Restart without bracket state: the entry bar height is unknown, so close.
            return True
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _take_profit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._take_profit_price <= 0.0:
            return False
        if is_long:
            return high >= self._take_profit_price
        return low <= self._take_profit_price

    def _open(self, side: OrderSide, close: float, height: float) -> None:
        if not self._enter(side, close):
            return
        if side == OrderSide.BUY:
            self._set_bracket_long(close, height)
        else:
            self._set_bracket_short(close, height)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _flip(self, side: OrderSide, price: float, height: float = 0.0) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._clear_brackets()
        self._deferred_entry = (side, price)
        self._deferred_height = height
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, self._deferred_height)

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema_fast = ema_next(self._ema_fast, close, int(self.config.ema_fast_length))
        self._ema_slow = ema_next(self._ema_slow, close, int(self.config.ema_slow_length))
        if self._ema_slow is not None:
            self._ema_slow_hist.append(self._ema_slow)

        buy = sell = False
        shift = int(self.config.ema_slow_shift)
        ema_slow_shifted = (
            self._ema_slow_hist[-(shift + 1)]
            if len(self._ema_slow_hist) > shift
            else None
        )
        outside = (
            self._prev_high is not None
            and self._prev_low is not None
            and high > self._prev_high
            and low < self._prev_low
        )
        if (
            trade
            and self._ema_fast is not None
            and ema_slow_shifted is not None
            and outside
        ):
            if close > self._ema_fast and close > ema_slow_shifted:
                buy = True
            if close < self._ema_fast and close < ema_slow_shifted:
                sell = True

        self._prev_high = high
        self._prev_low = low
        return buy, sell

    def _set_bracket_long(self, entry: float, height: float) -> None:
        tp_ratio = float(self.config.take_profit_ratio)
        sl_ratio = float(self.config.stop_loss_ratio)
        self._take_profit_price = entry + height * tp_ratio
        self._stop_price = entry - height * sl_ratio

    def _set_bracket_short(self, entry: float, height: float) -> None:
        tp_ratio = float(self.config.take_profit_ratio)
        sl_ratio = float(self.config.stop_loss_ratio)
        self._take_profit_price = entry - height * tp_ratio
        self._stop_price = entry + height * sl_ratio

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._ema_fast = None
        self._ema_slow = None
        self._ema_slow_hist.clear()
        self._prev_high = None
        self._prev_low = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
        self._deferred_height = 0.0
