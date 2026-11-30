from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from collections import deque

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


@dataclass(frozen=True)
class SwingSignals:
    """Signals produced after one completed source bar."""

    buy: bool = False
    sell: bool = False
    bearish_reversal: bool = False
    bullish_reversal: bool = False


class _SwingSignalState:
    """Incrementally reproduces the Pine EMA, SMA, RSI, and crossover rules."""

    def __init__(
        self,
        ema_length: int,
        sma_length: int,
        rsi_length: int,
        overbought: float,
        oversold: float,
    ) -> None:
        self.ema_length = ema_length
        self.sma_length = sma_length
        self.rsi_length = rsi_length
        self.overbought = overbought
        self.oversold = oversold
        self._closes: deque[float] = deque(maxlen=sma_length)
        self._ema: float | None = None
        self._previous_ema: float | None = None
        self._previous_sma: float | None = None
        self._previous_close: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._previous_rsi: float | None = None

    def update(self, open_price: float, high: float, close: float) -> SwingSignals:
        previous_ema = self._ema
        alpha = 2.0 / (self.ema_length + 1.0)
        self._ema = close if self._ema is None else alpha * close + (1.0 - alpha) * self._ema

        self._closes.append(close)
        sma = (
            sum(self._closes) / self.sma_length
            if len(self._closes) == self.sma_length
            else None
        )
        rsi = self._update_rsi(close)

        buy = False
        sell = False
        if (
            sma is not None
            and self._previous_sma is not None
            and previous_ema is not None
        ):
            buy = self._previous_sma >= previous_ema and sma < self._ema and high > sma
            sell = self._previous_sma <= previous_ema and sma > self._ema and open_price > close

        bearish_reversal = (
            rsi is not None
            and self._previous_rsi is not None
            and self._previous_rsi >= self.overbought
            and rsi < self.overbought
        )
        bullish_reversal = (
            rsi is not None
            and self._previous_rsi is not None
            and self._previous_rsi <= self.oversold
            and rsi > self.oversold
        )

        self._previous_ema = self._ema
        self._previous_sma = sma
        if rsi is not None:
            self._previous_rsi = rsi
        return SwingSignals(buy, sell, bearish_reversal, bullish_reversal)

    def _update_rsi(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.rsi_length:
                return None
            self._average_gain = sum(self._seed_gains) / self.rsi_length
            self._average_loss = sum(self._seed_losses) / self.rsi_length
        else:
            weight = self.rsi_length - 1
            self._average_gain = (self._average_gain * weight + gain) / self.rsi_length
            self._average_loss = (self._average_loss * weight + loss) / self.rsi_length
        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 0.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


STRATEGY_SLUG = "swing-trade-signals"


class SwingTradeSignalsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 5
    sma_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    overbought: PositiveFloat = 80.0
    oversold: PositiveFloat = 20.0
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SwingTradeSignals(Strategy):
    """EMA/SMA swing entries with the original candle confirmations.

    An EMA cross above the SMA enters long when the bar high is above the SMA.
    An SMA cross above the EMA enters short only on a bearish candle. Opposite
    signals reverse the current net position. RSI crossings are retained as
    informational reversal signals and do not alter the entry lifecycle.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a signal bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SwingTradeSignalsConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be below overbought")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SwingSignalState(
            ema_length=int(config.ema_length),
            sma_length=int(config.sma_length),
            rsi_length=int(config.rsi_length),
            overbought=float(config.overbought),
            oversold=float(config.oversold),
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
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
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
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        buy, sell = signals
        if buy and not is_long:
            side = OrderSide.BUY
        elif sell and not is_short:
            side = OrderSide.SELL
        else:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool = False) -> tuple[bool, bool]:
        signals = self._signals.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            close=bar.close.as_double(),
        )
        return signals.buy, signals.sell

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, compared scaled by 100."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._signals = _SwingSignalState(
            ema_length=int(self.config.ema_length),
            sma_length=int(self.config.sma_length),
            rsi_length=int(self.config.rsi_length),
            overbought=float(self.config.overbought),
            oversold=float(self.config.oversold),
        )
