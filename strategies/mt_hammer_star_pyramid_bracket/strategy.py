from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mt-hammer-star-pyramid-bracket"


def bracket_exit_hit(
    side: int,
    high: float,
    low: float,
    bracket_side: int,
    stop_price: float,
    take_profit: float,
) -> bool:
    """Return whether a completed bar touched the bracket, or no bracket matches the position."""
    if side == 0:
        return False
    if bracket_side != side:
        # No recorded bracket for this position (e.g. after a restart): close it.
        return True
    if side > 0:
        return low <= stop_price or high >= take_profit
    return high >= stop_price or low <= take_profit


class MtHammerStarPyramidBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    support_resistance_length: PositiveInt = 3
    sma_length: PositiveInt = 10
    risk_reward_ratio: PositiveFloat = 2.0
    max_drawdown_pct: PositiveFloat = 5.0
    max_pyramid_legs: PositiveInt = 2
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.72


class MtHammerStarPyramidBracket(Strategy):
    """Markttechnik hammer/shooting-star entries with pyramid brackets and drawdown gate.

    FMZ index 5609 (金融市场多维趋势跟踪金字塔式交易策略Multi-Dimensional-Trend-
    Following-Pyramid-Trading-Strategy.md). Pine: SMA(10) trend filter, 3-bar
    support/resistance, hammer and shooting-star patterns, ``pyramiding=2``, and
    bar-range risk-reward ``strategy.exit`` brackets. New entries blocked when
    equity drawdown exceeds 5%. Source ``period: 30m`` → ``30-MINUTE-LAST-EXTERNAL``.

    Review 2026-08-21: drawdown gate uses ``portfolio.equity`` (Pine
    ``strategy.equity``), not cash balance alone.

    Changelog 2026-09-26: Strategy Refactor V3. Every leg (at most
    ``max_pyramid_legs`` per direction, as in the source) is sized separately
    by the shared managed capital-fraction decision with the Runtime exposure
    snapshot, which counts the open legs and reserved opening orders;
    ``order_fraction`` replaces the account-balance ``notional_fraction``.
    Reversals close reduce-only first and open only after ``on_position_closed``
    proves the account flat with nothing pending. Bracket stop/target touches
    and a position without a recorded bracket (e.g. after a restart) cancel
    open orders and latch reduce-only closes until flat.
    """

    def __init__(self, config: MtHammerStarPyramidBracketConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_pyramid_legs) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_pyramid_legs exceeds exposure envelope")
        if not 0.1 <= config.max_drawdown_pct < 100.0:
            raise ValueError("max_drawdown_pct must be at least 0.1 and below 100")
        if config.risk_reward_ratio < 0.01:
            raise ValueError("risk_reward_ratio must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        sr_len = int(config.support_resistance_length)
        self._lows: deque[float] = deque(maxlen=sr_len)
        self._highs: deque[float] = deque(maxlen=sr_len)
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._equity_peak = 0.0
        self._long_legs = 0
        self._short_legs = 0
        self._stop_price = 0.0
        self._take_profit = 0.0
        self._bracket_side = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, dict[str, float | bool]] | None = None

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
        if signals is None:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        side = 1 if is_long else -1 if is_short else 0
        if side == 0 and not self._exit_pending:
            self._long_legs = 0
            self._short_legs = 0
        exit_now = side != 0 and bracket_exit_hit(
            side, high, low, self._bracket_side, self._stop_price, self._take_profit,
        )
        if exit_now or self._exit_pending:
            if self._latch_exit(side != 0) or exit_now:
                return
            is_long = is_short = False

        if self._has_pending():
            return

        drawdown_ok = self._drawdown_pct() > -float(self.config.max_drawdown_pct)
        if signals["buy"] and drawdown_ok:
            if is_short:
                self._reverse(OrderSide.BUY, signals)
                return
            if not is_long or self._long_legs < int(self.config.max_pyramid_legs):
                self._enter_leg(OrderSide.BUY, signals)
        elif signals["sell"] and drawdown_ok:
            if is_long:
                self._reverse(OrderSide.SELL, signals)
                return
            if not is_short or self._short_legs < int(self.config.max_pyramid_legs):
                self._enter_leg(OrderSide.SELL, signals)

    def _reverse(self, side: OrderSide, signals: dict[str, float | bool]) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._long_legs = 0
        self._short_legs = 0
        self._deferred_entry = (side, signals)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, signals = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._enter_leg(side, signals)

    def _enter_leg(self, side: OrderSide, signals: dict[str, float | bool]) -> None:
        """Submit one managed-size leg and move the shared bracket to it (source behavior)."""
        if not self._enter(side, float(signals["close"])):
            return
        if side == OrderSide.BUY:
            self._set_long_bracket(signals)
            self._long_legs += 1
        else:
            self._set_short_bracket(signals)
            self._short_legs += 1

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._long_legs = 0
        self._short_legs = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._bracket_side = 0
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._lows.append(low)
        self._highs.append(high)
        self._sma.update_raw(close)
        if (
            len(self._lows) < int(self.config.support_resistance_length)
            or not self._sma.initialized
        ):
            return None

        support = min(self._lows)
        resistance = max(self._highs)
        sma_val = float(self._sma.value)
        trend_up = close > sma_val
        trend_down = close < sma_val
        body = abs(close - open_)
        is_hammer = (
            close > open_
            and low < open_
            and (open_ - low) > 2.0 * body
        )
        is_shooting_star = (
            open_ > close
            and high > open_
            and (high - open_) > 2.0 * (open_ - close)
        )
        buy = sell = False
        if trade:
            buy = is_hammer and close > support and trend_up
            sell = is_shooting_star and close < resistance and trend_down
            equity = self._equity()
            if equity > self._equity_peak:
                self._equity_peak = equity

        return {
            "buy": buy,
            "sell": sell,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
        }

    def _set_long_bracket(self, signals: dict[str, float | bool]) -> None:
        high = float(signals["high"])
        low = float(signals["low"])
        close = float(signals["close"])
        rr = float(self.config.risk_reward_ratio)
        bar_range = high - low
        self._stop_price = low - bar_range * rr
        self._take_profit = close + (close - low) * rr
        self._bracket_side = 1

    def _set_short_bracket(self, signals: dict[str, float | bool]) -> None:
        high = float(signals["high"])
        low = float(signals["low"])
        close = float(signals["close"])
        rr = float(self.config.risk_reward_ratio)
        bar_range = high - low
        self._stop_price = high + bar_range * rr
        self._take_profit = close - (high - close) * rr
        self._bracket_side = -1

    def _equity(self) -> float:
        assert self.instrument is not None
        equity_map = self.portfolio.equity(venue=self.config.instrument_id.venue)
        equity = equity_map.get(self.instrument.settlement_currency)
        return equity.as_double() if equity is not None else 0.0

    def _drawdown_pct(self) -> float:
        equity = self._equity()
        if self._equity_peak <= 0.0:
            return 0.0
        return (equity - self._equity_peak) / self._equity_peak * 100.0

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._lows.clear()
        self._highs.clear()
        self._sma.reset()
        self._equity_peak = 0.0
        self._long_legs = 0
        self._short_legs = 0
        self._stop_price = 0.0
        self._take_profit = 0.0
        self._bracket_side = 0
        self._exit_pending = False
        self._deferred_entry = None
