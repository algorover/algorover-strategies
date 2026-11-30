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


STRATEGY_SLUG = "sma-crossover-rsi-filter-alerts"


def crossover_signals(
    previous_short: float,
    previous_long: float,
    current_short: float,
    current_long: float,
    rsi: float,
    overbought: float,
    oversold: float,
) -> tuple[bool, bool]:
    """Return the FMZ long and short signals for one completed bar."""
    buy_signal = previous_short <= previous_long and current_short > current_long and rsi < overbought
    sell_signal = previous_short >= previous_long and current_short < current_long and rsi > oversold
    return buy_signal, sell_signal


def percent_exit_hit(
    is_long: bool,
    entry_price: float,
    high: float,
    low: float,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> bool:
    """Return whether a completed bar touched either percent exit."""
    stop_fraction = stop_loss_pct / 100.0
    target_fraction = take_profit_pct / 100.0
    if is_long:
        stop = entry_price * (1.0 - stop_fraction)
        target = entry_price * (1.0 + target_fraction)
        return low <= stop or high >= target
    stop = entry_price * (1.0 + stop_fraction)
    target = entry_price * (1.0 - target_fraction)
    return high >= stop or low <= target


class _WilderRsi:
    """Maintain TradingView-compatible Wilder RSI from closing prices."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._seed_gains: deque[float] = deque(maxlen=length)
        self._seed_losses: deque[float] = deque(maxlen=length)
        self._previous_close: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> None:
        if self._previous_close is None:
            self._previous_close = close
            return

        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.length:
                return
            self._average_gain = sum(self._seed_gains) / self.length
            self._average_loss = sum(self._seed_losses) / self.length
        else:
            weight = self.length - 1
            self._average_gain = (self._average_gain * weight + gain) / self.length
            self._average_loss = (self._average_loss * weight + loss) / self.length

        if self._average_loss == 0.0:
            self.value = 100.0 if self._average_gain > 0.0 else 50.0
        else:
            relative_strength = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._previous_close = None
        self._average_gain = None
        self._average_loss = None
        self.value = None


class SmaCrossoverRsiFilterAlertsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_sma_length: PositiveInt = 50
    long_sma_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.24


class SmaCrossoverRsiFilterAlerts(Strategy):
    """SMA crossover strategy with RSI confirmation and percent risk exits.

    FMZ 454372 uses completed one-hour bars. A bullish cross enters long when
    RSI is below the overbought threshold, while a bearish cross enters short
    when RSI is above the oversold threshold. Opposite signals close and flip
    the position. Percent exits are anchored to the open position average.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.2 maps to ``leverage x order_fraction``). The
    source same-bar flip is replaced by a reduce-only close first; the new side opens only
    in ``on_position_closed`` once flat with nothing pending. The source percent stop and
    target from the actual average entry remain; a hit, or a net position without a
    strategy position record, cancels orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: SmaCrossoverRsiFilterAlertsConfig) -> None:
        super().__init__(config)
        if config.short_sma_length >= config.long_sma_length:
            raise ValueError("short_sma_length must be less than long_sma_length")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.rsi_overbought > 100.0:
            raise ValueError("rsi_overbought must be <= 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._short_sma = SimpleMovingAverage(int(config.short_sma_length))
        self._long_sma = SimpleMovingAverage(int(config.long_sma_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._previous_short: float | None = None
        self._previous_long: float | None = None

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool]:
        buy_signal, sell_signal = self._advance(bar.close.as_double())
        return {"long": buy_signal, "short": sell_signal, "exit_long": False, "exit_short": False}

    def _advance(self, close: float) -> tuple[bool, bool]:
        self._short_sma.update_raw(close)
        self._long_sma.update_raw(close)
        self._rsi.update(close)
        if not self._short_sma.initialized or not self._long_sma.initialized or self._rsi.value is None:
            return False, False

        current_short = float(self._short_sma.value)
        current_long = float(self._long_sma.value)
        buy_signal = sell_signal = False
        if self._previous_short is not None and self._previous_long is not None:
            buy_signal, sell_signal = crossover_signals(
                self._previous_short,
                self._previous_long,
                current_short,
                current_long,
                self._rsi.value,
                float(self.config.rsi_overbought),
                float(self.config.rsi_oversold),
            )
        self._previous_short = current_short
        self._previous_long = current_long
        return buy_signal, sell_signal







    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source 1%/2% percent exits from the actual average entry (restart-safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        return percent_exit_hit(
            is_long,
            entry,
            bar.high.as_double(),
            bar.low.as_double(),
            float(self.config.stop_loss_pct),
            float(self.config.take_profit_pct),
        )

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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float):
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
        self._short_sma.reset()
        self._long_sma.reset()
        self._rsi.reset()
        self._previous_short = None
        self._previous_long = None
        self._exit_pending = False
        self._deferred_entry = None
