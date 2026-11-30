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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Sma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._period:
            self.value = None
            return None
        self.value = sum(self._values) / self._period
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class _Rma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            self._seed.clear()
            return self.value
        self.value = (self.value * (self._period - 1) + value) / self._period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _Rsi:
    def __init__(self, period: int) -> None:
        self._avg_gain = _Rma(period)
        self._avg_loss = _Rma(period)
        self._prev: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev is None:
            self._prev = close
            return None
        delta = close - self._prev
        self._prev = close
        ag = self._avg_gain.update(max(delta, 0.0))
        al = self._avg_loss.update(max(-delta, 0.0))
        if ag is None or al is None:
            return None
        if al == 0.0:
            self.value = 100.0
            return self.value
        self.value = 100.0 - 100.0 / (1.0 + ag / al)
        return self.value

    def reset(self) -> None:
        self._avg_gain.reset()
        self._avg_loss.reset()
        self._prev = None
        self.value = None


class _Cci:
    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        self._values.append(src)
        if len(self._values) < self._period:
            self.value = None
            return None
        mean = sum(self._values) / self._period
        mad = sum(abs(item - mean) for item in self._values) / self._period
        if mad == 0.0:
            self.value = 0.0
            return self.value
        self.value = (src - mean) / (0.015 * mad)
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class _Sampled:
    def __init__(self, count: int, period: int) -> None:
        self._rmas = [_Rma(period) for _ in range(max(count, 0))]

    def update(self, value: float) -> float | None:
        current: float | None = value
        for rma in self._rmas:
            if current is None:
                return None
            current = rma.update(current)
        return current

    def reset(self) -> None:
        for rma in self._rmas:
            rma.reset()


STRATEGY_SLUG = "rainbow-magic-osc-cross-bracket"


class RainbowMagicOscCrossBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_trend_filter: bool = True
    rsi_weight: PositiveFloat = 0.33
    cci_weight: PositiveFloat = 0.33
    stoch_weight: PositiveFloat = 0.33
    fast_period: PositiveInt = 16
    slow_period: PositiveInt = 22
    sample_period: PositiveInt = 8
    sample_count: int = 2
    take_profit_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RainbowMagicOscCrossBracket(Strategy):
    """RSI/CCI/Stoch magic oscillator fast/slow cross with percent TP/SL.

    FMZ index 4577 (彩虹振荡器交易策略Rainbow-Oscillator-Trading-Strategy.md).
    Magic = w2*CCI + w1*(RSI-50) + w3*(Stoch-50); each side is double-RMA sampled.
    Long when slow crosses under fast (and fast is rising if trend filter is on);
    short on the opposite cross. Percent brackets from entry close. No
    ``period`` in the Pine header → ``1-HOUR-LAST-EXTERNAL``. Plot-only rainbow
    bands omitted. ``order_fraction`` replaces unspecified qty.

    Changelog:
    - 2026-09-26: Strategy Refactor V3 managed sizing (shared capital-fraction decision
      with the Runtime exposure snapshot) replaces the ``notional_fraction`` balance
      allocation. An opposite cross closes the open position reduce-only first and
      defers the new entry until ``on_position_closed`` proves the account flat with no
      pending orders. Bracket exits latch (cancel open orders, keep closing reduce-only
      until flat with nothing pending); an open position without bracket state (for
      example after a restart) rebuilds the percent bracket from ``avg_px_open``.
    - 2026-08-19: Bracket exits use bar high/low (Pine ``strategy.exit`` intrabar).
    """

    def __init__(self, config: RainbowMagicOscCrossBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.take_profit_pct >= 100.0:
            raise ValueError("take_profit_pct must be below 100")
        if int(config.sample_count) < 0:
            raise ValueError("sample_count must be >= 0")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        fast = int(config.fast_period)
        slow = int(config.slow_period)
        self._fast_rsi = _Rsi(fast)
        self._slow_rsi = _Rsi(slow)
        self._fast_cci = _Cci(fast)
        self._slow_cci = _Cci(slow)
        self._fast_highs: deque[float] = deque(maxlen=fast)
        self._fast_lows: deque[float] = deque(maxlen=fast)
        self._slow_highs: deque[float] = deque(maxlen=slow)
        self._slow_lows: deque[float] = deque(maxlen=slow)
        samples = int(config.sample_count)
        period = int(config.sample_period)
        self._fast_sample = _Sampled(samples, period)
        self._slow_sample = _Sampled(samples, period)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_price = 0.0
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or bracket_hit:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return
        if state["buy"] and not is_long:
            side = OrderSide.BUY
        elif state["sell"] and not is_short:
            side = OrderSide.SELL
        else:
            return
        close = float(state["close"])
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self._clear_bracket()
            self.close_all_positions(iid, reduce_only=True)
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

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent TP/SL from the entry close; restart rebuilds it from avg_px_open."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not positions or float(positions[0].avg_px_open) <= 0.0:
                # Net position without a strategy position record: exit, never hold unprotected.
                return True
            self._arm_bracket(float(positions[0].avg_px_open), long=is_long)
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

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

    def _advance(self, bar: Bar) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._fast_highs.append(high)
        self._fast_lows.append(low)
        self._slow_highs.append(high)
        self._slow_lows.append(low)
        fast_rsi = self._fast_rsi.update(close)
        slow_rsi = self._slow_rsi.update(close)
        fast_cci = self._fast_cci.update(close)
        slow_cci = self._slow_cci.update(close)
        fast_stoch = self._stoch(close, self._fast_highs, self._fast_lows)
        slow_stoch = self._stoch(close, self._slow_highs, self._slow_lows)
        if None in (fast_rsi, slow_rsi, fast_cci, slow_cci, fast_stoch, slow_stoch):
            return None
        w1 = float(self.config.rsi_weight)
        w2 = float(self.config.cci_weight)
        w3 = float(self.config.stoch_weight)
        magic_fast = w2 * fast_cci + w1 * (fast_rsi - 50.0) + w3 * (fast_stoch - 50.0)
        magic_slow = w2 * slow_cci + w1 * (slow_rsi - 50.0) + w3 * (slow_stoch - 50.0)
        sampled_fast = self._fast_sample.update(magic_fast)
        sampled_slow = self._slow_sample.update(magic_slow)
        if sampled_fast is None or sampled_slow is None:
            return None
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._prev_fast = sampled_fast
        self._prev_slow = sampled_slow
        if prev_fast is None or prev_slow is None:
            return None
        up_trend = sampled_fast > prev_fast
        trend_on = bool(self.config.use_trend_filter)
        crossunder = prev_slow >= prev_fast and sampled_slow < sampled_fast
        crossover = prev_slow <= prev_fast and sampled_slow > sampled_fast
        buy = (up_trend or not trend_on) and crossunder
        sell = (not up_trend or not trend_on) and crossover
        return {"buy": buy, "sell": sell, "close": close}

    @staticmethod
    def _stoch(close: float, highs: deque[float], lows: deque[float]) -> float | None:
        if len(highs) < highs.maxlen or len(lows) < lows.maxlen:
            return None
        highest = max(highs)
        lowest = min(lows)
        if highest == lowest:
            return 50.0
        return 100.0 * (close - lowest) / (highest - lowest)

    def _arm_bracket(self, entry: float, *, long: bool) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        self._entry_price = entry
        if long:
            self._take_profit_price = entry * (1.0 + tp)
            self._stop_price = entry * (1.0 - sl)
        else:
            self._take_profit_price = entry * (1.0 - tp)
            self._stop_price = entry * (1.0 + sl)

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._arm_bracket(price, long=side == OrderSide.BUY)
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
        self._exit_pending = False
        self._deferred_entry = None
        self._fast_rsi.reset()
        self._slow_rsi.reset()
        self._fast_cci.reset()
        self._slow_cci.reset()
        self._fast_highs.clear()
        self._fast_lows.clear()
        self._slow_highs.clear()
        self._slow_lows.clear()
        self._fast_sample.reset()
        self._slow_sample.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._clear_bracket()
