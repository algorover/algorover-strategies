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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    return previous_left <= previous_right and left > right


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


STRATEGY_SLUG = "sr-ratchet-macd-bracket-long"


class SrRatchetMacdBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 26
    macd_slow: PositiveInt = 100
    macd_signal: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 5.0
    take_profit_pct: PositiveFloat = 7.5
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SrRatchetMacdBracketLong(Strategy):
    """Ratchet support/resistance with slow MACD crossover long and percent bracket.

    FMZ index 4660 (支撑阻力与MACD长线策略Strategy-of-Support-Resistance-with-MACD-LONG.md).
    Executable Pine ratchets ``supportPrice`` to session low and ``resistancePrice`` to
    session high; long on MACD(26,100,9) crossover with positive histogram and
    ``close > supportPrice``; bracket stop 5% / limit 7.5%. Long-only. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3: the long entry goes through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). The source bracket (stop/target from the entry signal close) is
    kept and now checked on every completed bar; after a restart an open position gets its
    bracket rebuilt from the actual average entry, and a net position without a strategy
    position record is closed. Bracket exits latch (cancel orders, reduce-only close) until
    flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: SrRatchetMacdBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._support_price = 0.0
        self._resistance_price = 0.0
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        bullish = self._advance(bar, trade=True)

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        exit_hit = False
        if in_position and (not is_long or (
            self._stop_price <= 0.0 and not self._restore_bracket()
        )):
            # Unexpected short or a position without a strategy record: exit, never hold unprotected.
            exit_hit = True
        if in_position and not exit_hit:
            exit_hit = self._bracket_hit(high, low)
        if self._exit_pending or exit_hit:
            self._stop_price = self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = False

        if bullish is None or self._has_pending() or not bullish or is_long:
            return
        self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        low = bar.low.as_double()
        high = bar.high.as_double()
        close = bar.close.as_double()

        if self._support_price == 0.0 or low <= self._support_price:
            self._support_price = low
        if self._resistance_price == 0.0 or high >= self._resistance_price:
            self._resistance_price = high

        self._macd.update_raw(close)
        if not self._macd.initialized:
            return None

        macd = self._macd.line
        signal = float(self._macd.signal.value)
        histogram = macd - signal
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        self._prev_macd = macd
        self._prev_signal = signal

        if not trade or prev_macd is None or prev_signal is None:
            return None

        return (
            crossover(prev_macd, prev_signal, macd, signal)
            and histogram > 0.0
            and close > self._support_price
        )

    def _bracket_hit(self, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _restore_bracket(self) -> bool:
        """Rebuild the long bracket from the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        self._take_profit_price = entry * (1.0 + float(self.config.take_profit_pct) / 100.0)
        return True

    def _enter(self, price: float) -> None:
        self._stop_price = price * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        self._take_profit_price = price * (1.0 + float(self.config.take_profit_pct) / 100.0)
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._macd.reset()
        self._support_price = 0.0
        self._resistance_price = 0.0
        self._prev_macd = None
        self._prev_signal = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
