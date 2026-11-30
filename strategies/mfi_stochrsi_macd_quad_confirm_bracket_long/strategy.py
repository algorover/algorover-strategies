from __future__ import annotations

from collections import deque
from datetime import timedelta
from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mfi-stochrsi-macd-quad-confirm-bracket-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)

    def reset(self) -> None:
        self._up = 0.0
        self._down = 0.0
        self._prev = None
        self._count = 0
        self.value = 50.0
        self.initialized = False


class MfiStochRsiMacdQuadConfirmBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    mfi_length: PositiveInt = 14
    mfi_buy_max: PositiveFloat = 23.0
    mfi_sell_min: PositiveFloat = 80.0
    stoch_rsi_overbought: PositiveFloat = 80.0
    stoch_rsi_oversold: PositiveFloat = 34.0
    stoch_k_smooth: PositiveInt = 3
    stoch_d_smooth: PositiveInt = 2
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 2.1
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.48


class MfiStochRsiMacdQuadConfirmBracketLong(Strategy):
    """Quad-indicator consensus long with percent stop.

    FMZ index 5178 — Johns-Bitcoin-Intraday-Trading-Strategy-Based-on-Multiple-
    Indicators.md. Long when Stoch RSI bullish cross below oversold, MACD below
    signal with negative histogram, and MFI below 23; RSI filter is always true
    in Pine. Percent stop below entry. ``strategy.risk.allow_entry_in(long)``
    → long-only (short entries omitted). Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL``. Review 2026-08-20: StochRSI now uses
    ``ta.rsi(close)`` per Pine, not hlc3 deltas.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (one long position). The source stop is kept; after
    a restart an open position without recorded stop state gets its stop rebuilt
    from the actual average entry price, and a net position without a strategy
    position record is closed through a persistent exit latch (cancel open orders,
    keep closing reduce-only until flat with nothing pending; no entry meanwhile).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop rebuild on
    restart and exit latch.
    """

    def __init__(self, config: MfiStochRsiMacdQuadConfirmBracketLongConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._stoch_rsi_source = _WilderRsi(int(config.rsi_length))
        self._rsi1_hist: deque[float] = deque(maxlen=int(config.stoch_length) + 4)
        self._k_hist: deque[float] = deque(maxlen=int(config.stoch_k_smooth) + 2)
        self._d_hist: deque[float] = deque(maxlen=int(config.stoch_d_smooth) + 2)
        self._prev_k: float | None = None
        self._prev_d: float | None = None
        self._fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._mf_upper: deque[float] = deque(maxlen=int(config.mfi_length))
        self._mf_lower: deque[float] = deque(maxlen=int(config.mfi_length))
        self._prev_hlc3: float | None = None
        self._macd = 0.0
        self._macd_signal = 0.0
        self._hist = 0.0
        self._stop_price = 0.0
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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        low = bar.low.as_double()
        if is_long and self._stop_price <= 0.0 and not self._exit_pending:
            self._rebuild_stop()
        if self._exit_pending:
            self._latch_exit(is_long)
        elif is_long and self._stop_price > 0.0 and low <= self._stop_price:
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_price = 0.0
            is_long = False
        buy_sig = self._advance(bar, trade=True)
        if self._exit_pending or self._has_pending():
            return
        if buy_sig and not is_long:
            close = bar.close.as_double()
            sl = float(self.config.stop_loss_pct) / 100.0
            self._stop_price = close * (1.0 - sl)
            self._enter(close)

    def _rebuild_stop(self) -> None:
        """Restart recovery: rebuild the percent stop from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._exit_pending = True
            return
        self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)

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
        self._stop_price = 0.0
        return False

    def _mfi(self) -> float | None:
        length = int(self.config.mfi_length)
        if len(self._mf_upper) < length:
            return None
        upper = sum(self._mf_upper)
        lower = sum(self._mf_lower)
        if lower == 0.0:
            return 100.0
        if upper == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + upper / lower)

    def _stoch_rsi(self) -> tuple[float | None, float | None, bool, bool]:
        length = int(self.config.stoch_length)
        if len(self._rsi1_hist) < length:
            return None, None, False, False
        window = list(self._rsi1_hist)[-length:]
        lo = min(window)
        hi = max(window)
        rsi1 = window[-1]
        raw_k = 50.0 if hi == lo else 100.0 * (rsi1 - lo) / (hi - lo)
        self._k_hist.append(raw_k)
        smooth_k = int(self.config.stoch_k_smooth)
        smooth_d = int(self.config.stoch_d_smooth)
        if len(self._k_hist) < smooth_k:
            return None, None, False, False
        k = sum(list(self._k_hist)[-smooth_k:]) / smooth_k
        self._d_hist.append(k)
        if len(self._d_hist) < smooth_d:
            return k, None, False, False
        d = sum(list(self._d_hist)[-smooth_d:]) / smooth_d
        cross_up = (
            self._prev_k is not None
            and self._prev_d is not None
            and _crossed_over(self._prev_k, self._prev_d, k, d)
        )
        self._prev_k = k
        self._prev_d = d
        return k, d, cross_up, False

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0
        volume = bar.volume.as_double()
        change = 0.0 if self._prev_hlc3 is None else hlc3 - self._prev_hlc3
        self._prev_hlc3 = hlc3
        self._mf_upper.append(volume * hlc3 if change > 0.0 else 0.0)
        self._mf_lower.append(volume * hlc3 if change < 0.0 else 0.0)

        self._stoch_rsi_source.update(close)
        if self._stoch_rsi_source.initialized:
            self._rsi1_hist.append(self._stoch_rsi_source.value)

        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if self._fast.initialized and self._slow.initialized:
            self._macd = float(self._fast.value) - float(self._slow.value)
            self._signal.update_raw(self._macd)
            if self._signal.initialized:
                self._macd_signal = float(self._signal.value)
                self._hist = self._macd - self._macd_signal

        if not trade:
            self._stoch_rsi()
            return False

        mf = self._mfi()
        k, d, stoch_cross_up, _ = self._stoch_rsi()
        if mf is None or k is None or d is None or not self._signal.initialized:
            return False
        buy_stoch = stoch_cross_up and k < float(self.config.stoch_rsi_oversold)
        buy_macd = self._macd < self._macd_signal and self._hist < 0.0
        buy_mfi = mf < float(self.config.mfi_buy_max)
        return buy_stoch and buy_macd and buy_mfi

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_hlc3 = None
        self._prev_k = None
        self._prev_d = None
        self._stop_price = 0.0
        self._exit_pending = False
        self._stoch_rsi_source.reset()
        self._rsi1_hist.clear()
        self._k_hist.clear()
        self._d_hist.clear()
        self._mf_upper.clear()
        self._mf_lower.clear()
