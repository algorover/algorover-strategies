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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma200-stoch-rsi-macd-sma50-exit-flip"


class _Sma:
    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> None:
        self._values.append(value)
        if len(self._values) == self._values.maxlen:
            self.value = sum(self._values) / len(self._values)

    @property
    def initialized(self) -> bool:
        return self.value is not None


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _MacdEmaSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = fast
        self._slow = slow
        self._signal_period = signal
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._signal_ema: float | None = None
        self.macd = 0.0
        self.signal = 0.0
        self._signal_warmup = 0
        self.initialized = False

    def update(self, close: float) -> None:
        self._fast_ema = _ema_next(self._fast_ema, close, self._fast)
        self._slow_ema = _ema_next(self._slow_ema, close, self._slow)
        if self._fast_ema is None or self._slow_ema is None:
            return
        self.macd = self._fast_ema - self._slow_ema
        self._signal_ema = _ema_next(self._signal_ema, self.macd, self._signal_period)
        if self._signal_ema is not None:
            self.signal = self._signal_ema
            self._signal_warmup += 1
        if self._signal_warmup >= self._signal_period:
            self.initialized = True


class Sma200StochRsiMacdSma50ExitFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_mid_length: PositiveInt = 50
    sma_trend_length: PositiveInt = 200
    stoch_rsi_length: PositiveInt = 14
    stoch_k_smooth: PositiveInt = 3
    stoch_d_smooth: PositiveInt = 3
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    warmup_days: PositiveInt = 365
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Sma200StochRsiMacdSma50ExitFlip(Strategy):
    """SMA200 trend filter with StochRSI stance, MACD confirmation, and SMA50 exits.

    FMZ index 4284 (Multi-Indicator-Trend-Trading-System-with-Momentum-Analysis-Strategy.md).
    Long when close above SMA200, StochRSI %K above %D, and MACD above signal; short on the
    opposite stack. Close long below SMA50 and short above SMA50. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Review 2026-08-19: MACD switched from SMA to EMA to match Pine ``ta.macd``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    An SMA50 exit or an opposite signal closes the open position reduce-only first; a new
    side on the same bar opens only in ``on_position_closed`` once the account is flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry, then latches (cancel orders, keep closing) until flat with nothing
    pending; a position without a strategy record is closed the same way.
    """

    def __init__(self, config: Sma200StochRsiMacdSma50ExitFlipConfig) -> None:
        super().__init__(config)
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
        self._sma_mid = _Sma(int(config.sma_mid_length))
        self._sma_trend = _Sma(int(config.sma_trend_length))
        self._rsi = RelativeStrengthIndex(int(config.stoch_rsi_length), ma_type=MovingAverageType.WILDER)
        self._rsi_hist: deque[float] = deque(maxlen=int(config.stoch_rsi_length))
        self._stoch_k_raw: deque[float] = deque(maxlen=int(config.stoch_k_smooth))
        self._stoch_k = 0.0
        self._stoch_d = 0.0
        self._stoch_d_hist: deque[float] = deque(maxlen=int(config.stoch_d_smooth))
        self._macd = _MacdEmaSignal(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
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
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None:
            return
        buy_sig, sell_sig, exit_long, exit_short = signals
        close_needed = False
        if exit_long and is_long:
            close_needed = True
            is_long = False
        if exit_short and is_short:
            close_needed = True
            is_short = False
        side = None
        if buy_sig and not is_long:
            side = OrderSide.BUY
        elif sell_sig and not is_short:
            side = OrderSide.SELL
        if side is not None and (is_long or is_short):
            close_needed = True
        if close_needed:
            # Close first; any new side opens only once actually flat with nothing pending.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _update_stoch_rsi(self) -> bool:
        if not self._rsi.initialized:
            return False
        self._rsi_hist.append(float(self._rsi.value))
        if len(self._rsi_hist) < int(self.config.stoch_rsi_length):
            return False
        window = list(self._rsi_hist)
        lo, hi = min(window), max(window)
        raw_k = 50.0 if hi <= lo else 100.0 * (window[-1] - lo) / (hi - lo)
        self._stoch_k_raw.append(raw_k)
        if len(self._stoch_k_raw) < int(self.config.stoch_k_smooth):
            return False
        self._stoch_k = sum(self._stoch_k_raw) / len(self._stoch_k_raw)
        self._stoch_d_hist.append(self._stoch_k)
        if len(self._stoch_d_hist) < int(self.config.stoch_d_smooth):
            return False
        self._stoch_d = sum(self._stoch_d_hist) / len(self._stoch_d_hist)
        return True

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._sma_mid.update(close)
        self._sma_trend.update(close)
        self._rsi.update_raw(close)
        self._macd.update(close)
        if not (
            self._sma_mid.initialized
            and self._sma_trend.initialized
            and self._update_stoch_rsi()
            and self._macd.initialized
        ):
            return None
        sma_mid = float(self._sma_mid.value)
        sma_trend = float(self._sma_trend.value)
        buy_sig = close > sma_trend and self._stoch_k > self._stoch_d and self._macd.macd > self._macd.signal
        sell_sig = close < sma_trend and self._stoch_k < self._stoch_d and self._macd.macd < self._macd.signal
        exit_long = close < sma_mid
        exit_short = close > sma_mid
        if not trade:
            return buy_sig, sell_sig, exit_long, exit_short
        return buy_sig, sell_sig, exit_long, exit_short

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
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
        self._rsi_hist.clear()
        self._stoch_k_raw.clear()
        self._stoch_d_hist.clear()
        self._exit_pending = False
        self._deferred_entry = None
