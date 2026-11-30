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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-stoch-zone-profit-lock-long"


def _sma(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return sum(window) / length


class SmaStochZoneProfitLockLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    zone_length: PositiveInt = 20
    profit_lock_pct: PositiveFloat = 50.0
    tick_lock_activate_pct: PositiveFloat = 0.12
    tick_lock_secure_pct: PositiveFloat = 0.10
    sma_fast: PositiveInt = 19
    sma_slow: PositiveInt = 74
    stoch_length: PositiveInt = 60
    stoch_signal_length: PositiveInt = 10
    allow_long: bool = True
    allow_short: bool = False
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaStochZoneProfitLockLong(Strategy):
    """SMA color zone breakout long with trailing profit lock exits.

    FMZ index 4176 — 多重SMA区间突破与动态利润锁定量化交易策略-Multi-SMA-Zone-Breakout-with-Dynamic-Profit-Lock-Quantitative-Trading-Strategy.md.
    Pine SMA Color Strategy on daily bars: stochastic-driven SMA color states, price
    zone breakout above orange (75% level), and dual profit-lock exits (percent
    drawdown from max plus tick-based lock). Pine tick lock converted to
    ``tick_lock_activate_pct`` / ``tick_lock_secure_pct`` (0.12% / 0.10%) for crypto.
    SMA color follows stochastic ``d`` slope (``d > d[1]``), not ``k``.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    source percent drawdown lock (``profit_lock_pct`` below the highest high since entry,
    initially below the entry) is the loss exit; after a restart without local trade
    state it is rebuilt from the actual average entry, and a net long without a strategy
    position record (or an unexpected short) is closed. Every exit cancels open orders
    and latches reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: SmaStochZoneProfitLockLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.profit_lock_pct <= 99.99:
            raise ValueError("profit_lock_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        hist_cap = max(int(config.zone_length), int(config.stoch_length)) + 10
        self._highs: deque[float] = deque(maxlen=hist_cap)
        self._lows: deque[float] = deque(maxlen=hist_cap)
        self._closes: deque[float] = deque(maxlen=hist_cap)
        self._opens: deque[float] = deque(maxlen=3)
        self._k_hist: deque[float] = deque(maxlen=int(config.stoch_signal_length) + 5)
        self._prev_d: float | None = None
        self._prev_close: float | None = None
        self._sma_fast = SimpleMovingAverage(int(config.sma_fast))
        self._entry_price = 0.0
        self._max_price = 0.0
        self._profit_lock_level = 0.0
        self._tick_lock_active = False
        self._tick_lock_level = 0.0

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
        state = self._advance(bar, trade=True)
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        if self._exit_pending or is_short:
            # Long-only: an unexpected short is closed, never held.
            if self._latch_exit(is_long or is_short):
                return
            is_long = False
        if is_long and self._entry_price <= 0.0 and not self._restore_trade_state():
            # Net long without a strategy position record: exit rather than hold unprotected.
            self._clear_trade_state()
            self._latch_exit(True)
            return
        if state is None:
            return
        close = bar.close.as_double()
        low = bar.low.as_double()

        if is_long:
            self._max_price = max(self._max_price, bar.high.as_double())
            lock_pct = float(self.config.profit_lock_pct) / 100.0
            self._profit_lock_level = max(
                self._profit_lock_level,
                self._max_price * (1.0 - lock_pct),
            )
            activate = float(self.config.tick_lock_activate_pct) / 100.0
            secure = float(self.config.tick_lock_secure_pct) / 100.0
            if (
                not self._tick_lock_active
                and self._entry_price > 0.0
                and (self._max_price - self._entry_price) >= self._entry_price * activate
            ):
                self._tick_lock_active = True
                self._tick_lock_level = self._entry_price * (1.0 + secure)
            if state["exit_yellow"] or (
                self._profit_lock_level > 0.0 and low < self._profit_lock_level
            ) or (
                self._tick_lock_active
                and self._tick_lock_level > 0.0
                and low < self._tick_lock_level
            ):
                self._clear_trade_state()
                self._latch_exit(True)
                return

        if self._has_pending():
            return
        if not is_long and state["entry"] and self.config.allow_long:
            self._enter(close)
            self._entry_price = close
            self._max_price = close
            lock_pct = float(self.config.profit_lock_pct) / 100.0
            self._profit_lock_level = close * (1.0 - lock_pct)
            self._tick_lock_active = False
            self._tick_lock_level = 0.0

    def _sma_color(self, d: float) -> str:
        if d >= 80.0 or d <= 20.0:
            return "yellow"
        if self._prev_d is not None and d > self._prev_d:
            return "green"
        if self._prev_d is not None and d < self._prev_d:
            return "red"
        return "orange"

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._opens.append(open_)
        self._sma_fast.update_raw(close)

        zone_len = int(self.config.zone_length)
        if len(self._highs) < zone_len or len(self._lows) < zone_len:
            return None
        h = max(list(self._highs)[-zone_len:])
        l = min(list(self._lows)[-zone_len:])
        price_range = h - l
        lvl4 = l + price_range * 0.75
        lvl3 = l + price_range * 0.50

        stoch_len = int(self.config.stoch_length)
        if len(self._closes) < stoch_len:
            return None
        window_high = max(list(self._highs)[-stoch_len:])
        window_low = min(list(self._lows)[-stoch_len:])
        if window_high == window_low:
            k = 50.0
        else:
            k = 100.0 * (close - window_low) / (window_high - window_low)
        self._k_hist.append(k)
        sig_len = int(self.config.stoch_signal_length)
        d = _sma(self._k_hist, sig_len)
        if d is None or not self._sma_fast.initialized:
            if d is not None:
                self._prev_d = d
            return None

        color = self._sma_color(d)
        sma_val = float(self._sma_fast.value)
        prev_close = self._prev_close
        crossed_above_orange = (
            prev_close is not None and prev_close <= lvl4 and close > lvl4
        )
        green_candle = close > open_
        candle_above_orange = close > lvl4
        candle_above_sma = close > sma_val

        long1 = (
            color == "green"
            and green_candle
            and candle_above_orange
            and candle_above_sma
            and crossed_above_orange
        )
        long2 = color == "yellow" and crossed_above_orange and candle_above_sma
        entry = trade and (long1 or long2)
        exit_yellow = trade and close < lvl3

        self._prev_d = d
        self._prev_close = close
        if not trade:
            return None
        return {"entry": entry, "exit_yellow": exit_yellow}

    def _clear_trade_state(self) -> None:
        self._entry_price = 0.0
        self._max_price = 0.0
        self._profit_lock_level = 0.0
        self._tick_lock_active = False
        self._tick_lock_level = 0.0

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _restore_trade_state(self) -> bool:
        """Rebuild the drawdown lock from the actual average entry after a restart."""
        entry = self._fill_price()
        if entry is None:
            return False
        self._entry_price = entry
        self._max_price = max(self._max_price, entry)
        self._profit_lock_level = max(
            self._profit_lock_level,
            self._max_price * (1.0 - float(self.config.profit_lock_pct) / 100.0),
        )
        self._tick_lock_active = False
        self._tick_lock_level = 0.0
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._opens.clear()
        self._k_hist.clear()
        self._prev_d = None
        self._prev_close = None
        self._sma_fast.reset()
        self._clear_trade_state()
        self._exit_pending = False
