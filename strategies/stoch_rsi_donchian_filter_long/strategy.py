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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-rsi-donchian-filter-long"


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class StochRsiDonchianFilterLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    filter_ema_length: PositiveInt = 18
    donchian_length: PositiveInt = 90
    rsi_length: PositiveInt = 42
    stoch_length: PositiveInt = 42
    smooth_k: PositiveInt = 21
    lower_band: PositiveFloat = 35.0
    warmup_days: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochRsiDonchianFilterLong(Strategy):
    """StochRSI long above lower band while Donchian EMA filter is bullish.

    FMZ index 4904 (Bull-Trend-Riding-Strategy-Based-on-Stochastic-RSI-with-Special-
    Rules-for-Heavy-Bullish-Bias.md). Pine ``ema = highest(ema(high, 6), 30)``;
    long when ``close > ema`` and ``k > lowerband``; close on ``crossunder(k, lowerband)``.
    Source ``period: 3h`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 3h); bar lengths scaled
    ×3 (6→18, 30→90, 7→21, 14→42). StochRSI %K uses Pine 0–100 scale.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source only exits on a %K cross-down, so V3 adds a ``stop_loss_pct`` loss exit
    (not in the source): a completed bar low at the percentage below the actual average
    entry (``avg_px_open``) closes reduce-only and latches (cancel open orders, keep
    closing) until flat with nothing pending. A position without a strategy record, or
    an unexpected short, is closed the same way.
    """

    def __init__(self, config: StochRsiDonchianFilterLongConfig) -> None:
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
        self._exit_pending = False
        self._high_ema = ExponentialMovingAverage(int(config.filter_ema_length))
        self._ema_hist: deque[float] = deque(maxlen=int(config.donchian_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        hist = int(config.stoch_length) + int(config.smooth_k) + 5
        self._rsi_hist: deque[float] = deque(maxlen=hist)
        self._k_raw: deque[float] = deque(maxlen=int(config.smooth_k))
        self._last_k: float | None = None
        self._ema_filter = 0.0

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
        prev_k = self._last_k
        signals = self._advance(bar, trade=True)
        k = self._current_k()
        self._last_k = k
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending() or k is None or prev_k is None:
            return
        lower = float(self.config.lower_band)
        if is_long and _crossed_under(prev_k, lower, k, lower):
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if not is_long and k > lower and signals["bull_trend"]:
            self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        close = bar.close.as_double()
        self._high_ema.update_raw(high)
        bull_trend = False
        if self._high_ema.initialized:
            self._ema_hist.append(float(self._high_ema.value))
            if len(self._ema_hist) == self._ema_hist.maxlen:
                self._ema_filter = max(self._ema_hist)
                bull_trend = close > self._ema_filter

        self._rsi.update_raw(close)
        if self._rsi.initialized:
            rsi_100 = float(self._rsi.value) * 100.0
            self._rsi_hist.append(rsi_100)
            raw_k = self._raw_stoch()
            if raw_k is not None:
                self._k_raw.append(raw_k)

        if not trade:
            return None
        if self._ema_filter <= 0.0 or self._current_k() is None:
            return None
        return {"bull_trend": bull_trend}

    def _raw_stoch(self) -> float | None:
        period = int(self.config.stoch_length)
        if len(self._rsi_hist) < period:
            return None
        window = list(self._rsi_hist)[-period:]
        lo, hi = min(window), max(window)
        if hi <= lo:
            return 50.0
        return min(100.0, max(0.0, 100.0 * (window[-1] - lo) / (hi - lo)))

    def _current_k(self) -> float | None:
        smooth = int(self.config.smooth_k)
        if len(self._k_raw) < smooth:
            return None
        vals = list(self._k_raw)[-smooth:]
        return sum(vals) / len(vals)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        entry = self._fill_price()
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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._high_ema.reset()
        self._ema_hist.clear()
        self._rsi.reset()
        self._rsi_hist.clear()
        self._k_raw.clear()
        self._last_k = None
        self._ema_filter = 0.0
        self._exit_pending = False
