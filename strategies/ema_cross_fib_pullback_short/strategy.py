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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-cross-fib-pullback-short"


class EmaCrossFibPullbackShortConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 14
    mid_ema_length: PositiveInt = 28
    slow_sma_length: PositiveInt = 56
    lookback_bars: PositiveInt = 40
    lag_bars: PositiveInt = 12
    fib_entry_mult: PositiveFloat = 1.27
    fib_target_mult: PositiveFloat = 0.618
    stop_loss_pct: PositiveFloat = 0.004
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCrossFibPullbackShort(Strategy):
    """Golden-cross fib pullback limit short with percent stop.

    FMZ index 5063 (Moving-Average-Pullback-Strategy.md). On ``cross(ema14,
    sma56)`` with ``ema14 > ema28`` and ``ema14[12] < sma56[12]``, place a
    limit short at the 1.27 fib extension from the 40-bar low; take-profit at
    0.618 extension. Pine ``loss=400`` points converted to ``stop_loss_pct``
    0.004 for crypto. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders (market or resting limit) go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot, which counts a resting
    limit short as reserved exposure; no new setup is placed while any order is pending.
    The stop fixed at ``entry_limit x (1 + stop_loss_pct)`` is the loss exit. After a
    restart (no recorded levels) the stop is rebuilt from the actual ``avg_px_open`` (the
    fib take-profit is not recoverable); a position without a position record, or an
    unexpected long, is closed. Level exits latch (cancel open orders, keep closing) until
    actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart stop rebuild,
    exit latch.
    """

    def __init__(self, config: EmaCrossFibPullbackShortConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction of at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._ema_mid = ExponentialMovingAverage(int(config.mid_ema_length))
        self._sma_slow = SimpleMovingAverage(int(config.slow_sma_length))
        cap = max(int(config.lookback_bars), int(config.lag_bars)) + 5
        self._closes: deque[float] = deque(maxlen=cap)
        self._ema_hist: deque[float] = deque(maxlen=int(config.lag_bars) + 2)
        self._sma_hist: deque[float] = deque(maxlen=int(config.lag_bars) + 2)
        self._prev_ema: float | None = None
        self._prev_sma: float | None = None
        self._entry_limit: float | None = None
        self._take_profit: float | None = None
        self._vol_stop: float | None = None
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        exit_hit = in_position and self._levels_hit(long=is_long, high=high, low=low)
        signal = self._advance(close, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            self._clear_levels()
            in_position = False
        if signal is None:
            return
        if self._has_pending():
            return
        if signal["setup"] and not in_position:
            entry = signal["entry_limit"]
            if high >= entry:
                submitted = self._enter_short(close)
            else:
                submitted = self._submit_limit_short(entry)
            if submitted:
                self._entry_limit = entry
                self._take_profit = signal["take_profit"]
                self._vol_stop = entry * (1.0 + float(self.config.stop_loss_pct))

    def _levels_hit(self, *, long: bool, high: float, low: float) -> bool:
        if long:
            # A long is never opened by this short-only strategy: close rather than hold.
            return True
        if self._vol_stop is None:
            # Restart/external position: rebuild the stop from the actual average entry.
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0:
                return True
            self._vol_stop = entry * (1.0 + float(self.config.stop_loss_pct))
        if high >= self._vol_stop:
            return True
        return self._take_profit is not None and low <= self._take_profit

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

    def _advance(self, close: float, *, trade: bool) -> dict[str, float] | None:
        prev_ema = self._prev_ema
        prev_sma = self._prev_sma
        self._ema_fast.update_raw(close)
        self._ema_mid.update_raw(close)
        self._sma_slow.update_raw(close)
        self._closes.append(close)
        if not all(x.initialized for x in (self._ema_fast, self._ema_mid, self._sma_slow)):
            return None
        ema = float(self._ema_fast.value)
        ema_mid = float(self._ema_mid.value)
        sma = float(self._sma_slow.value)
        self._ema_hist.append(ema)
        self._sma_hist.append(sma)
        setup = False
        entry_limit = take_profit = 0.0
        lag = int(self.config.lag_bars)
        lookback = int(self.config.lookback_bars)
        if trade and prev_ema is not None and prev_sma is not None:
            crossed = (prev_ema <= prev_sma and ema > sma) or (prev_ema >= prev_sma and ema < sma)
            go_long = crossed and ema > ema_mid
            if go_long and len(self._ema_hist) > lag and len(self._sma_hist) > lag:
                ema_lag = self._ema_hist[-1 - lag]
                sma_lag = self._sma_hist[-1 - lag]
                if ema_lag < sma_lag and len(self._closes) >= lookback:
                    pivot = min(list(self._closes)[-lookback:])
                    prev_close = self._closes[-2] if len(self._closes) >= 2 else close
                    span = prev_close - pivot
                    entry_limit = span * float(self.config.fib_entry_mult) + pivot
                    take_profit = span * float(self.config.fib_target_mult) + pivot
                    setup = entry_limit > take_profit
        self._prev_ema = ema
        self._prev_sma = sma
        if not trade:
            return None
        if not setup:
            return {"setup": 0.0, "entry_limit": 0.0, "take_profit": 0.0}
        return {"setup": 1.0, "entry_limit": entry_limit, "take_profit": take_profit}

    def _clear_levels(self) -> None:
        self._entry_limit = None
        self._take_profit = None
        self._vol_stop = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def _enter_short(self, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
            ),
        )
        return True

    def _submit_limit_short(self, limit_price: float) -> bool:
        assert self.instrument is not None
        try:
            price = self.instrument.make_price(limit_price)
        except ValueError:
            return False
        qty = self._qty(limit_price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                price=price,
            ),
        )
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_mid.reset()
        self._sma_slow.reset()
        self._closes.clear()
        self._ema_hist.clear()
        self._sma_hist.clear()
        self._prev_ema = None
        self._prev_sma = None
        self._clear_levels()
        self._exit_pending = False
