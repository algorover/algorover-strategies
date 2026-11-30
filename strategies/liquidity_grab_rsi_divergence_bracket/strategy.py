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
from nautilus_trader.indicators import (
    AverageTrueRange,
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "liquidity-grab-rsi-divergence-bracket"


class LiquidityGrabRsiDivergenceBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    lookback: PositiveInt = 5
    ma_length: PositiveInt = 50
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class LiquidityGrabRsiDivergenceBracket(Strategy):
    """Liquidity sweep plus RSI divergence entries with ATR brackets.

    FMZ index 4831 (流动性捕捉与智能资金分歧指标结合策略). Long when a lookback
    low sweep reverses with RSI above its lookback minimum and close above SMA;
    short on high sweep with RSI below lookback maximum and close below SMA.
    Brackets: stop ``1.5×ATR``, target ``3×ATR`` (2R). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Nautilus RSI scaled to 0–100 for Pine parity.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An entry on a bar that started in
    a position (opposite-signal reversal or a same-bar take-profit re-entry) closes
    reduce-only first and opens only in ``on_position_closed`` once flat with no
    pending orders. The entry-anchored ATR stop cancels open orders and closes
    reduce-only, latching until actually flat with nothing pending (no entry on that
    path). A net position without recorded bracket state (restart) cannot rebuild
    the entry ATR distance and is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, deferred reversal,
    stop latch and orphan-position close.
    """

    def __init__(self, config: LiquidityGrabRsiDivergenceBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_multiplier < 0.1:
            raise ValueError("atr_multiplier must be at least 0.1")
        self._exit_pending = False
        self._deferred_entry: tuple[str, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.lookback)
        self._highs: deque[float] = deque(maxlen=lb + 2)
        self._lows: deque[float] = deque(maxlen=lb + 2)
        self._rsi_history: deque[float] = deque(maxlen=lb)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._ma = SimpleMovingAverage(int(config.ma_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._tp_price = 0.0
        self._sl_price = 0.0
        self._side: str = "flat"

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
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._has_pending():
            return

        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # A net position without matching bracket state (restart) is closed, never held.
        orphan = in_position and (
            self._sl_price <= 0.0 or self._side != ("long" if is_long else "short")
        )
        stop_hit = in_position and not orphan and self._stop_hit(long=is_long, high=high, low=low)
        if self._exit_pending or orphan or stop_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        target_hit = in_position and self._target_hit(long=is_long, high=high, low=low)
        if target_hit:
            self._clear_brackets()
            is_long = is_short = False

        buy_signal, sell_signal, sl_dist = signals
        side = None
        if buy_signal and not is_long:
            side = "long"
        elif sell_signal and not is_short:
            side = "short"
        if in_position and side is not None:
            # Open only once the prior position is actually closed (set before closing:
            # a synchronous fill runs on_position_closed inside close_all_positions).
            self._deferred_entry = (side, close, sl_dist)
        if in_position and (target_hit or side is not None):
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._open_bracket(side, close, sl_dist)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, sl_dist = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open_bracket(side, price, sl_dist)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def _advance(self, bar: Bar, trade: bool) -> tuple[bool, bool, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_high = self._prev_high
        prev_low = self._prev_low

        self._rsi.update_raw(close)
        self._ma.update_raw(close)
        self._atr.handle_bar(bar)

        lb = int(self.config.lookback)
        self._highs.append(high)
        self._lows.append(low)

        if (
            not self._rsi.initialized
            or not self._ma.initialized
            or not self._atr.initialized
            or len(self._highs) < lb + 1
            or prev_high is None
            or prev_low is None
        ):
            self._prev_high = high
            self._prev_low = low
            return None

        rsi_pct = float(self._rsi.value) * 100.0
        self._rsi_history.append(rsi_pct)
        if len(self._rsi_history) < lb:
            self._prev_high = high
            self._prev_low = low
            return None

        window_highs = list(self._highs)[-lb:]
        window_lows = list(self._lows)[-lb:]
        sweep_high = max(window_highs) == high and close < prev_high
        sweep_low = min(window_lows) == low and close > prev_low
        rsi_low = min(self._rsi_history)
        rsi_high = max(self._rsi_history)
        bullish = sweep_low and rsi_pct > rsi_low
        bearish = sweep_high and rsi_pct < rsi_high
        trend_up = close > float(self._ma.value)
        trend_down = close < float(self._ma.value)

        self._prev_high = high
        self._prev_low = low

        if not trade:
            return None

        sl_dist = float(self._atr.value) * float(self.config.atr_multiplier)
        return bullish and trend_up, bearish and trend_down, sl_dist

    def _open_bracket(self, side: str, entry: float, sl_dist: float) -> None:
        quantity = self._qty(entry)
        if quantity is None or sl_dist <= 0.0:
            return
        self._side = side
        if side == "long":
            self._sl_price = entry - sl_dist
            self._tp_price = entry + sl_dist * 2.0
            order_side = OrderSide.BUY
        else:
            self._sl_price = entry + sl_dist
            self._tp_price = entry - sl_dist * 2.0
            order_side = OrderSide.SELL
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
            ),
        )

    def _stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._sl_price <= 0.0:
            return False
        return low <= self._sl_price if long else high >= self._sl_price

    def _target_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._tp_price <= 0.0 or self._sl_price <= 0.0:
            return False
        return high >= self._tp_price if long else low <= self._tp_price

    def _clear_brackets(self) -> None:
        self._tp_price = 0.0
        self._sl_price = 0.0
        self._side = "flat"

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._rsi_history.clear()
        self._prev_high = None
        self._prev_low = None
        self._rsi.reset()
        self._ma.reset()
        self._atr.reset()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
