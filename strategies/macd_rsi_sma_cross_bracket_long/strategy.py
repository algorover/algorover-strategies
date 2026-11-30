from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _MacdSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.line = 0.0
        self.signal = 0.0
        self._prev_line: float | None = None
        self._prev_signal: float | None = None

    def update(self, close: float) -> bool:
        self._prev_line = self.line if self._signal.initialized else None
        self._prev_signal = self.signal if self._signal.initialized else None
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return False
        self.line = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.line)
        if not self._signal.initialized:
            return False
        self.signal = float(self._signal.value)
        if self._prev_line is None or self._prev_signal is None:
            return False
        return self._prev_line <= self._prev_signal and self.line > self.signal

    @property
    def initialized(self) -> bool:
        return self._signal.initialized

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.line = 0.0
        self.signal = 0.0
        self._prev_line = None
        self._prev_signal = None


STRATEGY_SLUG = "macd-rsi-sma-cross-bracket-long"


class MacdRsiSmaCrossBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 10
    macd_fast: PositiveInt = 9
    macd_slow: PositiveInt = 20
    macd_signal: PositiveInt = 7
    sma_short_period: PositiveInt = 15
    sma_long_period: PositiveInt = 38
    take_profit_pct: PositiveFloat = 0.05
    stop_loss_pct: PositiveFloat = 0.03
    trailing_stop_pct: PositiveFloat = 0.02
    rsi_max: PositiveFloat = 70.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdRsiSmaCrossBracketLong(Strategy):
    """MACD golden cross long with RSI and SMA stack plus percent brackets.

    FMZ index 4246 (Multi-Technical-Indicator-Trend-Following-Trading-Strategy.md).
    Long on ``ta.crossover(macdLine, signalLine)`` with RSI<70, close>smaShort and
    smaShort>smaLong. ``strategy.exit`` uses 5% TP, 3% SL, and 2% trailing stop
    from avg entry. Long-only (no short entries in Pine). Source ``period: 45m``
    remapped to ``1-HOUR-LAST-EXTERNAL`` (Binance no 45m); lengths scaled ×45/60.

    Strategy Refactor V3: the legacy ``notional_fraction`` 0.3 of account balance maps
    to ``order_fraction`` 0.3 of ``initial_capital`` at leverage 1; opening orders go
    only through the shared managed capital-fraction decision with the Runtime
    exposure snapshot, one long position at a time from flat with nothing pending.
    The source brackets (stop and take-profit from the actual average entry, trailing
    stop from the peak close) are kept; a bracket hit cancels open orders and latches
    reduce-only closing until flat with nothing pending, with no entry on that path.
    A position without a strategy position record (for example after a restart) is
    closed; with a record the brackets are rebuilt from ``avg_px_open``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and bracket exit latch.
    """

    def __init__(self, config: MacdRsiSmaCrossBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        if not 0.001 <= config.trailing_stop_pct < 1.0:
            raise ValueError("trailing_stop_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _MacdSignal(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._sma_short = SimpleMovingAverage(int(config.sma_short_period))
        self._sma_long = SimpleMovingAverage(int(config.sma_long_period))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_stop_price = 0.0
        self._peak_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        buy_event = self._advance(bar, trade=True)
        self._trade(bar, buy_event)

    def _trade(self, bar: Bar, entry_signal: bool) -> None:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        exit_hit = in_position and self._exit_hit(
            bar.high.as_double(), bar.low.as_double(), bar.close.as_double(), is_long=is_long,
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._has_pending() or in_position:
            return
        if entry_signal:
            self._enter(bar.close.as_double())

    def _exit_hit(self, high: float, low: float, close: float, *, is_long: bool) -> bool:
        """Source brackets from the actual average entry; no record or a short closes."""
        entry = self._average_entry()
        if not is_long or entry is None:
            return True
        if self._peak_price <= 0.0:
            # Restart without in-memory state: rebuild the trail peak from the average entry.
            self._peak_price = entry
        self._refresh_brackets(close)
        return (
            low <= self._stop_price
            or high >= self._take_profit_price
            or low <= self._trail_stop_price
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._reset_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        macd_cross = self._macd.update(close)
        self._rsi.update_raw(close)
        self._sma_short.update_raw(close)
        self._sma_long.update_raw(close)
        if (
            not self._macd.initialized
            or not self._rsi.initialized
            or not self._sma_short.initialized
            or not self._sma_long.initialized
        ):
            return False
        if not trade:
            return False
        rsi_val = float(self._rsi.value)
        sma_short = float(self._sma_short.value)
        sma_long = float(self._sma_long.value)
        return (
            macd_cross
            and rsi_val < float(self.config.rsi_max)
            and close > sma_short
            and sma_short > sma_long
        )

    def _refresh_brackets(self, close: float) -> None:
        avg = self._average_entry()
        if avg is None:
            return
        tp_pct = float(self.config.take_profit_pct)
        sl_pct = float(self.config.stop_loss_pct)
        trail_pct = float(self.config.trailing_stop_pct)
        self._take_profit_price = avg * (1.0 + tp_pct)
        self._stop_price = avg * (1.0 - sl_pct)
        self._peak_price = max(self._peak_price, close)
        self._trail_stop_price = self._peak_price * (1.0 - trail_pct)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _reset_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_stop_price = 0.0
        self._peak_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._reset_brackets()
        self._peak_price = price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._macd.reset()
        self._rsi.reset()
        self._sma_short.reset()
        self._sma_long.reset()
        self._reset_brackets()
        self._exit_pending = False
