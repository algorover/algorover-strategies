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

STRATEGY_SLUG = "sma-rsi-markov-state-flip"

_BULL = 1
_BEAR = 2
_NEUTRAL = 3


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._prev_close: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        if self._prev_close is None:
            self._prev_close = close
            return
        delta = close - self._prev_close
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if self._avg_gain is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) == self.period:
                self._avg_gain = sum(self._seed_gains) / self.period
                self._avg_loss = sum(self._seed_losses) / self.period
                if self._avg_loss == 0.0:
                    self.value = 100.0
                else:
                    rs = self._avg_gain / self._avg_loss
                    self.value = 100.0 - 100.0 / (1.0 + rs)
        else:
            assert self._avg_loss is not None
            self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
            self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
            if self._avg_loss == 0.0:
                self.value = 100.0
            else:
                rs = self._avg_gain / self._avg_loss
                self.value = 100.0 - 100.0 / (1.0 + rs)
        self._prev_close = close


class SmaRsiMarkovStateFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ma_length: PositiveInt = 10
    long_ma_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    volatility_length: PositiveInt = 20
    volatility_threshold: PositiveFloat = 1.5
    prob_bull_to_bear: float = 0.2
    prob_bull_to_neutral: float = 0.4
    prob_bear_to_bull: float = 0.3
    prob_bear_to_neutral: float = 0.4
    prob_neutral_to_bull: float = 0.3
    prob_neutral_to_bear: float = 0.2
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class SmaRsiMarkovStateFlip(Strategy):
    """SMA/RSI/volatility states with deterministic Markov transitions.

    FMZ index 5754 (Advanced-Markov-Model-Technical-Indicator-Fusion-Trading-Strategy.md).
    Bullish on SMA crossover with RSI below overbought; bearish on crossunder with RSI
    above oversold; Markov remap of next state drives long/short/flat. Pine ``math.random``
    replaced with modulo-10 counter (same expected split). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Volatility threshold tracked but not gating entries
    (plot-only in source).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite state closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The source has no loss exit, so the added ``stop_loss_pct`` closes
    reduce-only when a completed bar breaches the percentage from the actual average entry
    price (also after a restart); the stop latches (cancel open orders, keep closing) until
    flat with nothing pending. A net position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SmaRsiMarkovStateFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        vol_len = int(config.volatility_length)
        self._closes: deque[float] = deque(maxlen=vol_len)
        self._short_ma = SimpleMovingAverage(int(config.short_ma_length))
        self._long_ma = SimpleMovingAverage(int(config.long_ma_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._prev_short: float | None = None
        self._prev_long: float | None = None
        self._next_state: int | None = None
        self._transition_counter = 0
        self._initialized = False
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_now = self._exit_pending or (
            in_position
            and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        )
        # The Markov chain advances on every bar, including exit bars, as in the source.
        long_sig, short_sig = self._advance(bar, trade=True)
        if exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not self._initialized or self._has_pending():
            return
        close = bar.close.as_double()
        if long_sig and self.config.allow_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_sig and self.config.allow_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)
        elif not long_sig and not short_sig and self._next_state == _NEUTRAL:
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        # Scaled by 100 to avoid float misses exactly at the boundary.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _apply_markov(self, raw_state: int) -> int:
        counter = self._transition_counter
        cfg = self.config
        if raw_state == _BULL:
            if counter < cfg.prob_bull_to_bear * 10:
                return _BEAR
            if counter < (cfg.prob_bull_to_bear + cfg.prob_bull_to_neutral) * 10:
                return _NEUTRAL
            return _BULL
        if raw_state == _BEAR:
            if counter < cfg.prob_bear_to_bull * 10:
                return _BULL
            if counter < (cfg.prob_bear_to_bull + cfg.prob_bear_to_neutral) * 10:
                return _NEUTRAL
            return _BEAR
        if counter < cfg.prob_neutral_to_bull * 10:
            return _BULL
        if counter < (cfg.prob_neutral_to_bull + cfg.prob_neutral_to_bear) * 10:
            return _BEAR
        return _NEUTRAL

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._closes.append(close)
        self._short_ma.update_raw(close)
        self._long_ma.update_raw(close)
        self._rsi.update(close)

        long_sig = False
        short_sig = False

        if (
            self._short_ma.initialized
            and self._long_ma.initialized
            and self._rsi.initialized
            and len(self._closes) >= int(self.config.volatility_length)
        ):
            short_val = float(self._short_ma.value)
            long_val = float(self._long_ma.value)
            rsi = float(self._rsi.value or 50.0)
            bullish = (
                self._prev_short is not None
                and self._prev_long is not None
                and _crossed_over(self._prev_short, self._prev_long, short_val, long_val)
                and rsi < float(self.config.rsi_overbought)
            )
            bearish = (
                self._prev_short is not None
                and self._prev_long is not None
                and _crossed_under(self._prev_short, self._prev_long, short_val, long_val)
                and rsi > float(self.config.rsi_oversold)
            )
            if bullish:
                raw_state = _BULL
            elif bearish:
                raw_state = _BEAR
            else:
                raw_state = _NEUTRAL

            self._transition_counter = (self._transition_counter + 1) % 10
            self._next_state = self._apply_markov(raw_state)
            self._initialized = True

            if trade:
                if self._next_state == _BULL:
                    long_sig = True
                elif self._next_state == _BEAR:
                    short_sig = True

            self._prev_short = short_val
            self._prev_long = long_val

        return long_sig, short_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
        self._closes.clear()
        self._short_ma.reset()
        self._long_ma.reset()
        self._prev_short = None
        self._prev_long = None
        self._next_state = None
        self._transition_counter = 0
        self._initialized = False
        self._exit_pending = False
        self._deferred_entry = None
