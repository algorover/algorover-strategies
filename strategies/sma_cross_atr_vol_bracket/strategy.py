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
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-cross-atr-vol-bracket"


class SmaCrossAtrVolBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_length: PositiveInt = 10
    long_length: PositiveInt = 200
    sma200_length: PositiveInt = 200
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaCrossAtrVolBracket(Strategy):
    """SMA cross with ATR volatility filter and SMA200 bracket exits.

    FMZ index 3771 (多周期均线交叉与波动率过滤动态策略-Multi-Period-Moving-Average-Crossover-Strategy-with-Dynamic-Volatility-Filter.md).
    Executable Pine: ``crossover(sma10, sma200)`` long / ``crossunder`` short when
    ``ATR > multiplier * SMA(ATR)``; stop at ``sma200 * 0.999/1.001``; take-profit
    at entry close plus fixed points converted to ``take_profit_pct`` (Pine literal
    ``close + 7.5`` at ~75k BTC ≈ 0.01%). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. ``notional_fraction`` replaces Pine default sizing.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source SMA200 stop follows the moving average rather than the fill, so the added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry (``avg_px_open``), then
    latches (cancel orders, keep closing) until flat with nothing pending; a position
    without a strategy record is closed the same way. The source bracket is rebuilt from
    the actual fill when no level is recorded (after a restart). A flip closes first and
    opens the new side only after ``on_position_closed`` proves the account flat.
    """

    def __init__(self, config: SmaCrossAtrVolBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.short_length >= config.long_length:
            raise ValueError("short_length must be less than long_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._short = SimpleMovingAverage(int(config.short_length))
        self._long = SimpleMovingAverage(int(config.long_length))
        self._sma200 = SimpleMovingAverage(int(config.sma200_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._atr_values: deque[float] = deque(maxlen=int(config.atr_length))
        self._prev_short: float | None = None
        self._prev_slow: float | None = None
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

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(high, low, is_long=is_long)
        if in_position and not risk_exit and not self._exit_pending:
            if (self._stop_price <= 0.0 or self._take_profit_price <= 0.0) and self._sma200.initialized:
                entry = self._fill_price()
                if entry is not None:
                    # Restart: rebuild the source bracket from the actual fill.
                    self._set_brackets(long=is_long, entry=entry)
            self._refresh_brackets()
            if self._bracket_hit(long=is_long, high=high, low=low):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                # Re-read: a synchronous fill leaves the account flat; otherwise the close is pending.
                is_long = self.portfolio.is_net_long(trade_id)
                is_short = self.portfolio.is_net_short(trade_id)

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or risk_exit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        close = bar.close.as_double()
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_short = self._prev_short
        prev_slow = self._prev_slow
        self._short.update_raw(close)
        self._long.update_raw(close)
        self._sma200.update_raw(close)
        self._atr.handle_bar(bar)
        if self._atr.initialized:
            self._atr_values.append(float(self._atr.value))

        long_sig = short_sig = False
        if (
            trade
            and self._short.initialized
            and self._long.initialized
            and self._sma200.initialized
            and self._atr.initialized
            and len(self._atr_values) >= self._atr_values.maxlen
            and prev_short is not None
            and prev_slow is not None
        ):
            fast_val = float(self._short.value)
            slow_val = float(self._long.value)
            atr_val = float(self._atr.value)
            atr_sma = sum(self._atr_values) / len(self._atr_values)
            vol_ok = atr_val > float(self.config.atr_multiplier) * atr_sma
            if vol_ok and prev_short <= prev_slow and fast_val > slow_val:
                long_sig = True
            if vol_ok and prev_short >= prev_slow and fast_val < slow_val:
                short_sig = True

        if self._short.initialized and self._long.initialized:
            self._prev_short = float(self._short.value)
            self._prev_slow = float(self._long.value)
        return long_sig, short_sig

    def _set_brackets(self, *, long: bool, entry: float) -> None:
        sma200 = float(self._sma200.value)
        tp_frac = float(self.config.take_profit_pct) / 100.0
        if long:
            self._stop_price = sma200 * 0.999
            self._take_profit_price = entry * (1.0 + tp_frac)
        else:
            self._stop_price = sma200 * 1.001
            self._take_profit_price = entry * (1.0 - tp_frac)

    def _refresh_brackets(self) -> None:
        if not self._sma200.initialized:
            return
        sma200 = float(self._sma200.value)
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._stop_price = sma200 * 0.999
        elif self.portfolio.is_net_short(self.config.instrument_id):
            self._stop_price = sma200 * 1.001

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
        self._set_brackets(long=side == OrderSide.BUY, entry=price)
        return True

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._short.reset()
        self._long.reset()
        self._sma200.reset()
        self._atr.reset()
        self._atr_values.clear()
        self._prev_short = None
        self._prev_slow = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
