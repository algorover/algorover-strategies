from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-rsi-grid-oscillation-flip"


def stop_loss_hit(side: int, low: float, high: float, average_entry: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar touched the percent stop from the actual average entry."""
    if side > 0:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side < 0:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class MtfRsiGridOscillationFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf1_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    htf2_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    rsi_length: PositiveInt = 42
    oversold: PositiveInt = 30
    overbought: PositiveInt = 70
    grid_factor: PositiveFloat = 1.2
    lot_multiplier: PositiveFloat = 1.5
    max_grid: PositiveInt = 5
    daily_target_pct: PositiveFloat = 4.0
    drawdown_pct: PositiveFloat = 0.02
    atr_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.16


class MtfRsiGridOscillationFlip(Strategy):
    """Multi-timeframe RSI alignment with ATR-scaled grid adds and daily target.

    FMZ index 4031 (Multi-Timeframe-Dynamic-Grid-RSI-Trend-Oscillation-Trading-Strategy.md).
    Initial long when signal, 15m, and 4h RSI are oversold; short when all overbought.
    Grid adds on adverse ATR moves with geometric sizing; reverse signal closes all.
    Daily profit target and open-profit drawdown guard. Source ``period: 3h`` (Binance has no
    3h) → ``1-HOUR-LAST-EXTERNAL``; RSI length rescaled 14×(180/60)=42; HTF1 ``60`` → ``15-MINUTE``,
    HTF2 ``240`` → ``4-HOUR``.

    Changelog 2026-09-26: Strategy Refactor V3. The initial leg and each of the
    at most ``max_grid - 1`` grid adds (source bound) are sized separately by the
    shared managed capital-fraction decision with the Runtime exposure snapshot;
    ``order_fraction`` replaces the account-balance ``base_equity_fraction`` and
    ``lot_multiplier ** level`` is the bounded strategy size multiplier. Daily
    target and drawdown use Runtime current equity instead of the cash balance.
    An added ``stop_loss_pct`` stop from the actual average entry, the drawdown
    guard, the daily target, and a position without an average entry cancel
    open orders and latch reduce-only closes until flat. A reverse signal
    closes reduce-only and does not open on the same bar.
    """

    def __init__(self, config: MtfRsiGridOscillationFlipConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        ladder = sum(float(config.lot_multiplier) ** k for k in range(int(config.max_grid)))
        if config.order_fraction * ladder > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x grid ladder exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf1_bar_type = _derive_bar_type(config.instrument_id, config.htf1_bar_spec)
        self.htf2_bar_type = _derive_bar_type(config.instrument_id, config.htf2_bar_spec)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._htf1_rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._htf2_rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length))
        self._grid_level = 0
        self._last_entry_price = 0.0
        self._target_reached = False
        self._day_key: tuple[int, int, int] | None = None
        self._daily_profit_target = 0.0
        self._session_start_equity = 0.0
        self._htf1_rsi_val: float | None = None
        self._htf2_rsi_val: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (self.signal_bar_type, self.htf1_bar_type, self.htf2_bar_type):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf1_bar_type:
            self._advance_htf1(data)
        elif data.bar_type == self.htf2_bar_type:
            self._advance_htf2(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf1_bar_type:
            self._advance_htf1(bar)
            return
        if bar.bar_type == self.htf2_bar_type:
            self._advance_htf2(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        close = bar.close.as_double()
        self._maybe_reset_day(bar)
        signals = self._advance(bar, trade=True)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_now = in_position and self._stop_triggered(1 if is_long else -1, bar)

        target_hit = self._check_daily_target(close)
        if target_hit or self._check_drawdown(bar.close) or stop_now or self._exit_pending:
            self._grid_level = 0
            self._last_entry_price = 0.0
            if self._latch_exit(in_position) or in_position:
                return
            is_long = is_short = False

        if signals is None:
            return
        if signals["reverse"]:
            # Close reduce-only; never open the opposite side while it is still open.
            self._flatten_all()
            return

        if not is_long and not is_short:
            self._grid_level = 0
            self._last_entry_price = 0.0

        grid_space = signals["grid_space"]
        if is_long and not signals["sell"] and grid_space > 0.0:
            if (
                self._last_entry_price > 0.0
                and close < self._last_entry_price - grid_space
                and self._grid_level < int(self.config.max_grid)
                and not self._target_reached
            ):
                self._enter_grid(OrderSide.BUY, close)
        elif is_short and not signals["buy"] and grid_space > 0.0:
            if (
                self._last_entry_price > 0.0
                and close > self._last_entry_price + grid_space
                and self._grid_level < int(self.config.max_grid)
                and not self._target_reached
            ):
                self._enter_grid(OrderSide.SELL, close)

        if self._has_pending():
            return

        if signals["buy"] and not is_long and not is_short and not self._target_reached:
            self._grid_level = 1
            self._last_entry_price = close
            self._enter(OrderSide.BUY, close, level=0)
        elif signals["sell"] and not is_long and not is_short and not self._target_reached:
            self._grid_level = 1
            self._last_entry_price = close
            self._enter(OrderSide.SELL, close, level=0)

    def _stop_triggered(self, side: int, bar: Bar) -> bool:
        """Return whether the added loss stop fired or the position has no average entry."""
        average_entry = self._average_entry()
        if average_entry is None:
            return True
        return stop_loss_hit(
            side,
            bar.low.as_double(),
            bar.high.as_double(),
            average_entry,
            float(self.config.stop_loss_pct),
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _advance_htf1(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._htf1_rsi.update_raw(close)
        if self._htf1_rsi.initialized:
            self._htf1_rsi_val = float(self._htf1_rsi.value)

    def _advance_htf2(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._htf2_rsi.update_raw(close)
        if self._htf2_rsi.initialized:
            self._htf2_rsi_val = float(self._htf2_rsi.value)

    def _maybe_reset_day(self, bar: Bar) -> None:
        dt = datetime.fromtimestamp(bar.ts_event / 1e9, tz=timezone.utc)
        day_key = (dt.year, dt.month, dt.day)
        if self._day_key == day_key:
            return
        self._day_key = day_key
        self._target_reached = False
        self._grid_level = 0
        self._last_entry_price = 0.0
        equity = self._equity_estimate(bar.close.as_double()) or 0.0
        self._session_start_equity = equity
        self._daily_profit_target = equity * float(self.config.daily_target_pct) / 100.0

    def _equity_estimate(self, price: float) -> float | None:
        """Return Runtime current equity; None when the snapshot is unavailable."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
        except OrderSizingError:
            return None
        return float(snapshot.current_equity)

    def _check_daily_target(self, price: float) -> bool:
        if self._target_reached or self._session_start_equity <= 0.0:
            return self._target_reached
        equity = self._equity_estimate(price)
        if equity is None:
            return False
        pnl = equity - self._session_start_equity
        if pnl >= self._daily_profit_target:
            self._target_reached = True
            return True
        return False

    def _check_drawdown(self, last_price) -> bool:
        if self.instrument is None:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return False
        unrealized = 0.0
        for position in positions:
            pnl = position.unrealized_pnl(last_price)
            if pnl is not None:
                unrealized += float(pnl.as_double())
        equity = self._equity_estimate(float(last_price))
        if equity is None:
            return False
        limit = -float(self.config.drawdown_pct) * equity
        return unrealized < limit

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        if not self._rsi.initialized or not self._atr.initialized:
            return None
        if self._htf1_rsi_val is None or self._htf2_rsi_val is None:
            return None
        if not trade:
            return None

        rsi_val = float(self._rsi.value)
        oversold = float(self.config.oversold)
        overbought = float(self.config.overbought)
        buy = rsi_val < oversold and self._htf1_rsi_val < oversold and self._htf2_rsi_val < oversold
        sell = rsi_val > overbought and self._htf1_rsi_val > overbought and self._htf2_rsi_val > overbought
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        reverse = (sell and is_long) or (buy and is_short)
        grid_space = float(self._atr.value) * float(self.config.grid_factor)
        return {
            "buy": buy,
            "sell": sell,
            "reverse": reverse,
            "grid_space": grid_space,
        }

    def _enter(self, side: OrderSide, price: float, *, level: int) -> bool:
        qty = self._qty(price, level)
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

    def _enter_grid(self, side: OrderSide, price: float) -> None:
        if not self._enter(side, price, level=self._grid_level):
            return
        self._grid_level += 1
        self._last_entry_price = price

    def _qty(self, price: float, level: int = 0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
                strategy_size_multiplier=(
                    float(c.lot_multiplier) ** level if level > 0 else 1.0
                ),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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

    def _flatten_all(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._grid_level = 0
        self._last_entry_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in (self.signal_bar_type, self.htf1_bar_type, self.htf2_bar_type):
            self.unsubscribe_bars(bar_type)
