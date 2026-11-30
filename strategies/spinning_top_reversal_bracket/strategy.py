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


STRATEGY_SLUG = "spinning-top-reversal-bracket"


class SpinningTopReversalBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    body_ratio: PositiveFloat = 0.3
    wick_balance_ratio: PositiveFloat = 0.2
    stop_buffer_pct: PositiveFloat = 0.1
    reward_risk_ratio: PositiveFloat = 1.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SpinningTopReversalBracket(Strategy):
    """Spinning-top reversal after three same-color candles with 1:1.5 brackets.

    FMZ index 3843 (多因子顶部旋转反转策略与风险收益优化系统). Long when three
    prior red candles then green spinning top; short mirrored. Pine fixed 4-point
    SL converted to ``stop_buffer_pct`` (0.1% below low / above high). Source
    ``period: 3h`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 3h).

    Managed runtime (Strategy Refactor V3): opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes the open position
    reduce-only first and opens the new side (with its brackets) only after
    ``on_position_closed`` proves the account flat with no pending orders. A bracket
    touch cancels open orders and latches reduce-only closes until flat with nothing
    pending; a position without bracket state (restart) is closed the same way because
    the source stop distance comes from the signal bar and cannot be rebuilt.
    """

    def __init__(self, config: SpinningTopReversalBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_buffer_pct <= 50.0:
            raise ValueError("stop_buffer_pct must be between 0.01 and 50")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._greens: deque[bool] = deque(maxlen=3)
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        unprotected = in_position and self._stop_price <= 0.0 and not self._has_pending()
        bracket_hit = in_position and self._bracket_hit(long=is_long, high=high, low=low)
        signals = self._advance(bar, trade=True)
        if self._exit_pending or unprotected or bracket_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._clear_brackets()
            self._deferred_entry = (side, close, low, high)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close, low, high)

    def _open(self, side: OrderSide, close: float, low: float, high: float) -> None:
        self._enter(side, close)
        self._set_brackets(entry=close, low=low, high=high, long=side == OrderSide.BUY)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close, low, high = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, close, low, high)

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_green = close > open_px
        is_red = close < open_px
        three_prev_green = len(self._greens) == 3 and all(self._greens)
        three_prev_red = len(self._greens) == 3 and not any(self._greens)
        if len(self._greens) < 3:
            if is_green:
                self._greens.append(True)
            elif is_red:
                self._greens.append(False)
            return None
        color_bull = three_prev_red and is_green
        color_bear = three_prev_green and is_red
        body = abs(close - open_px)
        upper = high - max(close, open_px)
        lower = min(close, open_px) - low
        span = high - low
        spinning = False
        if span > 0.0:
            spinning = body < span * float(self.config.body_ratio) and abs(upper - lower) <= span * float(
                self.config.wick_balance_ratio,
            )
        if is_green:
            self._greens.append(True)
        elif is_red:
            self._greens.append(False)
        long_sig = color_bull and spinning
        short_sig = color_bear and spinning
        if not trade:
            return False, False
        return long_sig, short_sig

    def _set_brackets(self, *, entry: float, low: float, high: float, long: bool) -> None:
        buf = entry * float(self.config.stop_buffer_pct) / 100.0
        if long:
            self._stop_price = low - buf
            risk = entry - self._stop_price
            self._take_profit_price = entry + risk * float(self.config.reward_risk_ratio)
        else:
            self._stop_price = high + buf
            risk = self._stop_price - entry
            self._take_profit_price = entry - risk * float(self.config.reward_risk_ratio)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._greens.clear()
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
