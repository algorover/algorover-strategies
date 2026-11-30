from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(previous: float | None, current: float | None, level: float = 0.0) -> bool:
    """Return whether a value moved from at-or-below to above a level."""
    return previous is not None and current is not None and previous <= level < current


def entry_signals(
    *,
    previous_fast: float | None,
    previous_slow: float | None,
    fast: float | None,
    slow: float | None,
    previous_delta: float | None,
    delta: float | None,
    open_price: float,
    close_price: float,
    pump_pct: float,
) -> dict[str, bool]:
    """Return the three independent FMZ long-entry branches."""
    ma_cross = (
        previous_fast is not None
        and previous_slow is not None
        and fast is not None
        and slow is not None
        and previous_fast <= previous_slow
        and fast > slow
    )
    return {
        "ma_cross": ma_cross,
        "macd_cross": crossed_over(previous_delta, delta),
        "pump": close_price > open_price * (1.0 + pump_pct / 100.0),
    }


def bracket_exit(
    *,
    open_price: float,
    high_price: float,
    low_price: float,
    entry_price: float,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> str | None:
    """Return the first bracket leg reached under TradingView bar-path rules."""
    stop_price = entry_price * (1.0 - stop_loss_pct / 100.0)
    take_price = entry_price * (1.0 + take_profit_pct / 100.0)
    if open_price <= stop_price:
        return "stop"
    if open_price >= take_price:
        return "take_profit"
    stop_hit = low_price <= stop_price
    take_hit = high_price >= take_price
    if stop_hit and take_hit:
        # TradingView models the first intrabar leg toward the extreme nearest the open.
        return "take_profit" if high_price - open_price < open_price - low_price else "stop"
    if stop_hit:
        return "stop"
    if take_hit:
        return "take_profit"
    return None


class _MacdDelta:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def value(self) -> float | None:
        if not self.initialized:
            return None
        return self.line - float(self.signal.value)

    def update(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = float(self.fast.value) - float(self.slow.value)
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


STRATEGY_SLUG = "momentum-breakout-moving-average"


class MomentumBreakoutMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    base_length: PositiveInt = 100
    macd_signal_length: PositiveInt = 9
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    pump_pct: PositiveFloat = 6.0
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 6.0
    warmup_days: PositiveInt = 100
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class MomentumBreakoutMovingAverage(Strategy):
    """Long-only SMA, MACD-delta, and candle-breakout strategy.

    This ports FMZ strategy 430776 on its source daily bars. Any one of the
    three entry branches opens a single long position. The position closes
    when its fixed entry-price stop or take-profit level is reached.

    Managed runtime contract (Strategy Refactor V3): the legacy ``notional_fraction``
    0.1 of account balance maps to ``order_fraction`` 0.1 of ``initial_capital`` at
    leverage 1, sized by the shared capital-fraction decision with the Runtime exposure
    snapshot; entries open only from flat with nothing pending. A stop or take-profit
    exit cancels open orders and closes reduce-only through a persistent latch until
    flat with nothing pending; no entry on that path. After a restart without the
    in-memory entry price the levels are rebuilt from the actual average entry price,
    and a position without a strategy position record is closed.
    """

    def __init__(self, config: MomentumBreakoutMovingAverageConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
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
        self._closes: deque[float] = deque(
            maxlen=max(int(config.fast_length), int(config.slow_length), int(config.base_length)),
        )
        self._macd = _MacdDelta(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._previous_delta: float | None = None
        self._entry_price = 0.0
        self._exit_pending = False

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
        if self._risk_exit(bar) or self._has_pending():
            return
        if not self._is_in_position() and any(signals.values()):
            self._enter(bar.close.as_double())

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the source bracket through the exit latch; True while exiting."""
        trade_id = self.config.instrument_id
        in_position = self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id)
        hit = in_position and self._bracket_hit(bar)
        if self._exit_pending or hit:
            return self._latch_exit(in_position)
        return False

    def _bracket_hit(self, bar: Bar) -> bool:
        """Evaluate the fixed stop/take-profit; rebuild the level after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not self.portfolio.is_net_long(self.config.instrument_id):
            # No strategy position record, or an unexpected short: exit, never hold unprotected.
            return True
        if self._entry_price <= 0.0:
            self._entry_price = float(positions[0].avg_px_open)
            if self._entry_price <= 0.0:
                return True
        return bracket_exit(
            open_price=bar.open.as_double(),
            high_price=bar.high.as_double(),
            low_price=bar.low.as_double(),
            entry_price=self._entry_price,
            stop_loss_pct=float(self.config.stop_loss_pct),
            take_profit_pct=float(self.config.take_profit_pct),
        ) is not None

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
        self._entry_price = 0.0
        return False

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        self._entry_price = 0.0

    @staticmethod
    def _average(values: deque[float], length: int) -> float | None:
        if len(values) < length:
            return None
        window = list(values)[-length:]
        return sum(window) / length

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_price = bar.open.as_double()
        close_price = bar.close.as_double()
        self._closes.append(close_price)
        self._macd.update(close_price)
        fast = self._average(self._closes, int(self.config.fast_length))
        slow = self._average(self._closes, int(self.config.slow_length))
        # The source base SMA is plot-only, but computing it preserves indicator warm-up.
        self._average(self._closes, int(self.config.base_length))
        delta = self._macd.value
        signals = entry_signals(
            previous_fast=self._previous_fast,
            previous_slow=self._previous_slow,
            fast=fast,
            slow=slow,
            previous_delta=self._previous_delta,
            delta=delta,
            open_price=open_price,
            close_price=close_price,
            pump_pct=float(self.config.pump_pct),
        )
        self._previous_fast = fast
        self._previous_slow = slow
        self._previous_delta = delta
        return signals if trade else None

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_price = price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _quantity(self, price: float):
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
        self._closes.clear()
        self._macd.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._previous_delta = None
        self._entry_price = 0.0
        self._exit_pending = False
