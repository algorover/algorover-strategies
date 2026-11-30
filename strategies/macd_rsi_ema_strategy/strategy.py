from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "macd-rsi-ema-strategy"


def entry_direction(
    *,
    close: float,
    ema_fast: float,
    ema_slow: float,
    macd: float,
    macd_signal: float,
    rsi: float,
    rsi_signal: float,
) -> int:
    """Return 1 for the source long condition, -1 for short, or 0 otherwise."""
    if close > ema_fast and close > ema_slow and macd > macd_signal and rsi > rsi_signal:
        return 1
    if close < ema_fast and close < ema_slow and macd < macd_signal and rsi < rsi_signal:
        return -1
    return 0


class _Ema:
    """Reproduce PineScript EMA seeding and recurrence for a numeric series."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.value = 0.0
        self.count = 0

    @property
    def initialized(self) -> bool:
        return self.count >= self.period

    def update_raw(self, value: float) -> None:
        if self.count == 0:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        self.count += 1

    def reset(self) -> None:
        self.value = 0.0
        self.count = 0


class _Rsi:
    """Reproduce the Wilder-smoothed RSI used by PineScript version 4."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.initialized = False

    def update_raw(self, value: float) -> None:
        if self.previous is None:
            self.previous = value
            return
        change = value - self.previous
        self.previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if not self.initialized:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.period:
                return
            self.average_gain = sum(self.seed_gains) / self.period
            self.average_loss = sum(self.seed_losses) / self.period
            self.initialized = True
        else:
            self.average_gain = ((self.period - 1) * self.average_gain + gain) / self.period
            self.average_loss = ((self.period - 1) * self.average_loss + loss) / self.period
        if self.average_loss == 0.0:
            self.value = 100.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + self.average_gain / self.average_loss)

    def reset(self) -> None:
        self.previous = None
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.initialized = False


class MacdRsiEmaStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MACD, RSI, and EMA strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length_1: PositiveInt = 5
    ema_length_2: PositiveInt = 20
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal_length: PositiveInt = 20
    sma_length_1: PositiveInt = 5
    sma_length_2: PositiveInt = 10
    sma_length_3: PositiveInt = 50
    sma_length_4: PositiveInt = 200
    line_width: PositiveInt = 1
    rsi_length: PositiveInt = 14
    rsi_signal_length: PositiveInt = 20
    psar_start: PositiveFloat = 0.02
    psar_increment: PositiveFloat = 0.02
    psar_maximum: PositiveFloat = 0.2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 200
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.02
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.024


class MacdRsiEmaStrategy(Strategy):
    """Bar-based migration of FMZ strategy 443246.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    100-USDT cash value plus the open quantity on reversal). An opposite signal closes
    reduce-only first and opens only in ``on_position_closed`` once flat with nothing
    pending. The source has no loss exit, so ``stop_loss_pct`` closes when a completed bar
    breaches that distance from the actual average entry (also after a restart); a net
    position without a strategy position record is closed. Risk exits latch until flat
    with nothing pending.
    """

    def __init__(self, config: MacdRsiEmaStrategyConfig) -> None:
        super().__init__(config)
        if config.macd_fast >= config.macd_slow:
            raise ValueError("MACD fast length must be less than slow length")
        if config.psar_start > config.psar_maximum:
            raise ValueError("PSAR start must not exceed its maximum")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.ema_1 = _Ema(config.ema_length_1)
        self.ema_2 = _Ema(config.ema_length_2)
        self.macd_fast = _Ema(config.macd_fast)
        self.macd_slow = _Ema(config.macd_slow)
        self.macd_signal = _Ema(config.macd_signal_length)
        self.rsi = _Rsi(config.rsi_length)
        self.rsi_signal = _Ema(config.rsi_signal_length)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        direction = self._advance(bar, trade=True)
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
        if not direction or self._has_pending():
            return
        close = bar.close.as_double()
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if direction > 0 and not is_long:
            if is_short:
                self._flip(side, close)
            else:
                self._enter(side, close)
        elif direction < 0 and not is_short:
            if is_long:
                self._flip(side, close)
            else:
                self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        self.ema_1.update_raw(close)
        self.ema_2.update_raw(close)
        self.macd_fast.update_raw(close)
        self.macd_slow.update_raw(close)
        macd = self.macd_fast.value - self.macd_slow.value
        self.macd_signal.update_raw(macd)
        rsi_was_initialized = self.rsi.initialized
        self.rsi.update_raw(close)
        if self.rsi.initialized:
            self.rsi_signal.update_raw(self.rsi.value)

        if not trade or not rsi_was_initialized or not self.rsi_signal.initialized:
            return None
        return entry_direction(
            close=close,
            ema_fast=self.ema_1.value,
            ema_slow=self.ema_2.value,
            macd=macd,
            macd_signal=self.macd_signal.value,
            rsi=self.rsi.value,
            rsi_signal=self.rsi_signal.value,
        )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema_1.reset()
        self.ema_2.reset()
        self.macd_fast.reset()
        self.macd_slow.reset()
        self.macd_signal.reset()
        self.rsi.reset()
        self.rsi_signal.reset()
        self._exit_pending = False
        self._deferred_entry = None
