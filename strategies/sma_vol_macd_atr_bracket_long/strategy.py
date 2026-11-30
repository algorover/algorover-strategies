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


STRATEGY_SLUG = "sma-vol-macd-atr-bracket-long"


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class SmaVolMacdAtrBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    profit_target_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 3.0
    atr_length: PositiveInt = 10
    atr_multiplier: PositiveFloat = 1.5
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 65.0
    rsi_oversold: PositiveFloat = 35.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    volume_sma_length: PositiveInt = 20
    volume_threshold: PositiveFloat = 1.5
    ma_fast_length: PositiveInt = 5
    ma_slow_length: PositiveInt = 13
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaVolMacdAtrBracketLong(Strategy):
    """Multi-filter volatility capture long with percent and ATR brackets.

    FMZ index 3977 (Multi-Indicator-Fusion-Volatility-Capture-Adaptive-Trend-Following-Strategy.md).
    Long when fast SMA above slow, bar range exceeds ATR×1.5, RSI between 35–65, MACD bullish,
    volume spike, and close above fast SMA. Exit at 5% target or max(3% stop, ATR×1.5 stop) with
    ATR trailing from highs. Pine 30-day ``timenow`` filter omitted (backtest window fixed).
    Source ``period: 1h``; ``margin_short=0`` long-only.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (legacy account-balance
    ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The source target,
    stop and ATR trail are kept; target/stop exits latch (cancel open orders, keep closing
    reduce-only) until actually flat with nothing pending. After a restart an open long
    without local bracket state rebuilds target, stop and trail from the actual average
    entry price (``avg_px_open``); a net position without a strategy position record or an
    unexpected short is closed.
    """

    def __init__(self, config: SmaVolMacdAtrBracketLongConfig) -> None:
        super().__init__(config)
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.ma_fast_length >= config.ma_slow_length:
            raise ValueError("ma_fast_length must be less than ma_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma_fast = SimpleMovingAverage(int(config.ma_fast_length))
        self._ma_slow = SimpleMovingAverage(int(config.ma_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._volume_sma = SimpleMovingAverage(int(config.volume_sma_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._profit_target = 0.0
        self._stop_price = 0.0
        self._trail_stop = 0.0
        self._in_position = False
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
        entry_sig = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        atr_val = self._atr.value
        exit_now = is_short  # long-only strategy: an unexpected short is closed, never held
        if is_long and not self._exit_pending:
            if not self._in_position and not self._rebuild_brackets(atr_val):
                # Net position without a strategy position record: exit rather than hold unprotected.
                exit_now = True
            else:
                if atr_val is not None:
                    trail_dist = atr_val * float(self.config.atr_multiplier)
                    self._trail_stop = max(self._trail_stop, high - trail_dist)
                effective_stop = max(self._stop_price, self._trail_stop)
                if high >= self._profit_target or low <= effective_stop:
                    exit_now = True
        if self._exit_pending or exit_now:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = False
        if entry_sig is None or self._has_pending():
            return
        if entry_sig and not is_long and atr_val is not None:
            self._enter(close, atr_val)

    def _rebuild_brackets(self, atr_val: float | None) -> bool:
        """Rebuild target, stop and trail from the actual average entry (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        mult = float(self.config.atr_multiplier)
        self._profit_target = entry * (1.0 + float(self.config.profit_target_pct) / 100.0)
        stop_pct = entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        if atr_val is not None:
            self._stop_price = max(stop_pct, entry - mult * atr_val)
            self._trail_stop = entry - mult * atr_val
        else:
            self._stop_price = stop_pct
            self._trail_stop = 0.0
        self._in_position = True
        return True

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

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._ma_fast.update_raw(close)
        self._ma_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._volume_sma.update_raw(volume)
        self._atr.update(high, low, close)
        if not (
            self._ma_fast.initialized
            and self._ma_slow.initialized
            and self._rsi.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._volume_sma.initialized
            and self._atr.value is not None
        ):
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)
        ma_fast = float(self._ma_fast.value)
        ma_slow = float(self._ma_slow.value)
        rsi_val = float(self._rsi.value) * 100.0
        atr_val = self._atr.value
        atr_threshold = atr_val * float(self.config.atr_multiplier)
        price_range = high - low
        macd_bullish = macd_line > signal_line and macd_line > 0.0
        volume_spike = volume > float(self._volume_sma.value) * float(self.config.volume_threshold)
        entry = (
            ma_fast > ma_slow
            and price_range > atr_threshold
            and rsi_val < float(self.config.rsi_overbought)
            and rsi_val > float(self.config.rsi_oversold)
            and macd_bullish
            and volume_spike
            and close > ma_fast
        )
        if not trade:
            return entry
        return entry

    def _enter(self, close: float, atr_val: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        pct_tp = float(self.config.profit_target_pct) / 100.0
        pct_sl = float(self.config.stop_loss_pct) / 100.0
        mult = float(self.config.atr_multiplier)
        self._profit_target = close * (1.0 + pct_tp)
        stop_pct = close * (1.0 - pct_sl)
        atr_stop = close - mult * atr_val
        self._stop_price = max(stop_pct, atr_stop)
        self._trail_stop = close - mult * atr_val
        self._in_position = True

    def _clear_brackets(self) -> None:
        self._profit_target = 0.0
        self._stop_price = 0.0
        self._trail_stop = 0.0
        self._in_position = False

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
        self._ma_fast.reset()
        self._ma_slow.reset()
        self._rsi.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._volume_sma.reset()
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._clear_brackets()
        self._exit_pending = False
