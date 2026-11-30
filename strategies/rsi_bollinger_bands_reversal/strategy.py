from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "rsi-bollinger-bands-reversal"


class _WilderRsi:
    """Pine-compatible RSI using Wilder's smoothed average gains and losses."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._previous_close: float | None = None
        self.value = 50.0
        self.initialized = False

    def update(self, close: float) -> None:
        if self._previous_close is None:
            self._previous_close = close
            return

        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) == self._period:
                self._average_gain = sum(self._gains) / self._period
                self._average_loss = sum(self._losses) / self._period
                self.initialized = True
        else:
            weight = self._period - 1
            self._average_gain = (self._average_gain * weight + gain) / self._period
            self._average_loss = (self._average_loss * weight + loss) / self._period

        if not self.initialized:
            return
        if self._average_loss == 0.0:
            self.value = 100.0 if self._average_gain > 0.0 else 50.0
        else:
            relative_strength = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self._gains.clear()
        self._losses.clear()
        self._average_gain = None
        self._average_loss = None
        self._previous_close = None
        self.value = 50.0
        self.initialized = False


class _SignalEngine:
    """Evaluate the two simultaneous Pine crossover conditions at bar close."""

    def __init__(
        self,
        *,
        rsi_length: int,
        overbought: float,
        oversold: float,
        bb_length: int,
        bb_deviation: float,
    ) -> None:
        self._overbought = overbought
        self._oversold = oversold
        self._bb_length = bb_length
        self._bb_deviation = bb_deviation
        self._rsi = _WilderRsi(rsi_length)
        self._closes: deque[float] = deque(maxlen=bb_length)
        self._previous_rsi: float | None = None
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None

    def update(self, close: float) -> tuple[bool, bool] | None:
        self._closes.append(close)
        self._rsi.update(close)
        if not self._rsi.initialized or len(self._closes) < self._bb_length:
            return None

        basis = sum(self._closes) / self._bb_length
        variance = sum((value - basis) ** 2 for value in self._closes) / self._bb_length
        deviation = self._bb_deviation * sqrt(variance)
        upper = basis + deviation
        lower = basis - deviation

        long_signal = False
        short_signal = False
        if self._previous_rsi is not None:
            assert self._previous_close is not None
            assert self._previous_upper is not None
            assert self._previous_lower is not None
            rsi_crossed_up = self._previous_rsi <= self._oversold and self._rsi.value > self._oversold
            close_crossed_up = self._previous_close <= self._previous_lower and close > lower
            rsi_crossed_down = (
                self._previous_rsi >= self._overbought and self._rsi.value < self._overbought
            )
            close_crossed_down = self._previous_close >= self._previous_upper and close < upper
            long_signal = rsi_crossed_up and close_crossed_up
            short_signal = rsi_crossed_down and close_crossed_down

        self._previous_rsi = self._rsi.value
        self._previous_close = close
        self._previous_upper = upper
        self._previous_lower = lower
        return long_signal, short_signal

    def reset(self) -> None:
        self._rsi.reset()
        self._closes.clear()
        self._previous_rsi = None
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None


class RsiBollingerBandsReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    overbought: PositiveFloat = 70.0
    oversold: PositiveFloat = 30.0
    bb_length: PositiveInt = 20
    bb_deviation: PositiveFloat = 2.0
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class RsiBollingerBandsReversal(Strategy):
    """Flip long or short when RSI and price cross their reversal levels together.

    This ports FMZ strategy 440988. A long entry requires RSI to cross above the
    oversold level while close crosses above the lower Bollinger Band. A short
    entry uses the inverse crossings at the overbought level and upper band.
    Opposite entries replace the current position, matching Pine strategy.entry.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the fixed ``trade_size``
    of one unit). An opposite signal closes reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending (the port closed and opened in the
    same bar). The source has no loss exit, so ``stop_loss_pct`` closes when a completed bar
    breaches that distance from the actual average entry (also after a restart); a net
    position without a strategy position record is closed. Risk exits latch until flat with
    nothing pending.
    """

    def __init__(self, config: RsiBollingerBandsReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be less than overbought")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalEngine(
            rsi_length=int(config.rsi_length),
            overbought=float(config.overbought),
            oversold=float(config.oversold),
            bb_length=int(config.bb_length),
            bb_deviation=float(config.bb_deviation),
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._signals.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals.update(bar.close.as_double())
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        long_signal, short_signal = signals
        close = bar.close.as_double()
        if long_signal and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_signal and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._exit_pending = False
        self._deferred_entry = None
