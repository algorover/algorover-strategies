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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-rsi-bb-atr-trail"


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


def _pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


class StochRsiBbAtrTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    profit_pct: PositiveFloat = 1.0
    enable_shorts: bool = True
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    bb_buy_offset: PositiveFloat = 0.5
    bb_sell_offset: PositiveFloat = 0.5
    rsi_length: PositiveInt = 14
    stoch_rsi_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    rsi_buy: PositiveFloat = 30.0
    rsi_sell: PositiveFloat = 70.0
    atr_length: PositiveInt = 20
    trail_atr_length: PositiveInt = 10
    atr_multiplier: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochRsiBbAtrTrail(Strategy):
    """StochRSI + half-BB band entries with profit-gated signal exits and ATR trail.

    FMZ index 3260 (Momentum-Trading-Strategy-Based-on-Multi-factor-Model.md). Dragon Bot
    defaults: shorts on, flipping off, stoploss off, ATR trailing on. Long when
    ``close < bbbuy and krsi < buyRSI and close > close[1]``; symmetric short.
    Closes require 1% profit plus mirrored signal; ATR trail uses ``scaler - Trail_ATR``.
    ADX/EMA stacks and date filters are unused. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The ATR trail distance widens with volatility, so V3 adds a ``stop_loss_pct``
    backstop (not in the source; the Dragon Bot percent stoploss stays off): a completed
    bar low (long) / high (short) at the percentage from the actual average entry
    (``avg_px_open``) closes reduce-only. Trail and backstop exits cancel open orders and
    latch reduce-only closes until flat with nothing pending. After a restart the entry
    and trail anchor are rebuilt from ``avg_px_open``; a position without a strategy
    record is closed.
    """

    def __init__(self, config: StochRsiBbAtrTrailConfig) -> None:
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
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._basis = SimpleMovingAverage(int(config.bb_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 5)
        self._rsi_hist: deque[float] = deque(maxlen=int(config.stoch_rsi_length) + int(config.smooth_k) + 5)
        self._k_raw: deque[float] = deque(maxlen=int(config.smooth_k) + 2)
        self._atr = _WilderRma(int(config.atr_length))
        self._trail_atr = _WilderRma(int(config.trail_atr_length))
        self._prev_close: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._entry_price = 0.0
        self._scaler = 0.0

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._update_indicators(bar)
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if in_position and not stop_hit and self._entry_price <= 0.0:
            # Restart without local state: rebuild entry and trail anchor from the actual fill.
            self._entry_price = self._scaler = self._fill_price() or 0.0
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
            self._entry_price = self._scaler = 0.0
        if state is None or self._has_pending():
            return
        profit_ratio = float(self.config.profit_pct) / 100.0
        if is_long:
            trail_atr = state["trail_atr"]
            if trail_atr is not None and close > self._scaler + trail_atr:
                self._scaler = close
            trail_hit = trail_atr is not None and close < self._scaler - trail_atr
            profit_ok = close > self._entry_price * (1.0 + profit_ratio)
            signal_exit = profit_ok and state["close_long_signal"]
            if trail_hit or signal_exit:
                self._latch_exit(True)
                self._entry_price = self._scaler = 0.0
                return
        elif is_short:
            trail_atr = state["trail_atr"]
            if trail_atr is not None and close < self._scaler - trail_atr:
                self._scaler = close
            trail_hit = trail_atr is not None and close > self._scaler + trail_atr
            profit_ok = close < self._entry_price * (1.0 - profit_ratio)
            signal_exit = profit_ok and state["close_short_signal"]
            if trail_hit or signal_exit:
                self._latch_exit(True)
                self._entry_price = self._scaler = 0.0
                return
        if not is_long and not is_short:
            if state["open_long"]:
                if self._enter(OrderSide.BUY, close):
                    self._entry_price = self._scaler = close
            elif self.config.enable_shorts and state["open_short"]:
                if self._enter(OrderSide.SELL, close):
                    self._entry_price = self._scaler = close

    def _update_indicators(self, bar: Bar) -> dict | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        tr = high - low
        if self._prev_high is not None and self._prev_low is not None and self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        atr_val = self._atr.update(tr)
        trail_base = self._trail_atr.update(tr)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        self._rsi.update_raw(close)
        self._basis.update_raw(close)
        self._closes.append(close)
        if not self._rsi.initialized or not self._basis.initialized:
            return None
        stdev = _pine_stdev(self._closes, int(self.config.bb_length))
        if stdev is None:
            return None
        basis = float(self._basis.value)
        dev = float(self.config.bb_mult) * stdev
        bbbuy = basis - dev * float(self.config.bb_buy_offset)
        bbsell = basis + dev * float(self.config.bb_sell_offset)
        self._rsi_hist.append(float(self._rsi.value))
        krsi = self._krsi()
        if krsi is None or atr_val is None or trail_base is None:
            return None
        trail_atr = trail_base * float(self.config.atr_multiplier)
        rising = prev_close is not None and close > prev_close
        falling = prev_close is not None and close < prev_close
        return {
            "trail_atr": trail_atr,
            "open_long": close < bbbuy and krsi < float(self.config.rsi_buy) and rising,
            "open_short": close > bbsell and krsi > float(self.config.rsi_sell) and falling,
            "close_long_signal": close > bbsell and krsi > float(self.config.rsi_sell) and falling,
            "close_short_signal": close < bbsell and krsi < float(self.config.rsi_sell) and rising,
        }

    def _krsi(self) -> float | None:
        period = int(self.config.stoch_rsi_length)
        if len(self._rsi_hist) < period:
            return None
        window = list(self._rsi_hist)[-period:]
        lo, hi = min(window), max(window)
        raw = 50.0 if hi <= lo else 100.0 * (window[-1] - lo) / (hi - lo)
        self._k_raw.append(raw)
        if len(self._k_raw) < int(self.config.smooth_k):
            return None
        vals = list(self._k_raw)[-int(self.config.smooth_k) :]
        return sum(vals) / len(vals)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._rsi.reset()
        self._basis.reset()
        self._closes.clear()
        self._rsi_hist.clear()
        self._k_raw.clear()
        self._atr.reset()
        self._trail_atr.reset()
        self._prev_close = None
        self._prev_high = None
        self._prev_low = None
        self._entry_price = 0.0
        self._scaler = 0.0
        self._exit_pending = False
