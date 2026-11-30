from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "rsi50-ema-long-only-strategy"


class Rsi50EmaLongOnlyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ Pine inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 11
    multiplier: float = 2.0
    rsi_period: PositiveInt = 20
    rsi_cap: float = 50.0
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class _WilderAverage:
    """Incremental Pine-style RMA with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _PineSignalState:
    """Calculate Pine bar-close signals without relying on extension indicators.

    The returned tuple is ``(bull_cross, bear_cross, rsi_entry, rsi_exit)``.
    The last two values preserve the source calculations, although its order IDs
    and nested conditions make them ineffective for position changes.
    """

    def __init__(self, length: int, multiplier: float, rsi_period: int, rsi_cap: float) -> None:
        self.length = length
        self.multiplier = multiplier
        self.rsi_period = rsi_period
        self.rsi_cap = rsi_cap
        self._closes: deque[float] = deque(maxlen=2)
        self._previous_close: float | None = None
        self._ema: float | None = None
        self._atr = _WilderAverage(length)
        self._rsi_up = _WilderAverage(rsi_period)
        self._rsi_down = _WilderAverage(rsi_period)
        self._previous_price: float | None = None
        self._previous_bull_level: float | None = None
        self._previous_bear_level: float | None = None
        self._previous_rsi: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool, bool, bool]:
        self._closes.append(close)
        price = sum(self._closes) / 2.0 if len(self._closes) == 2 else None

        alpha = 2.0 / (self.length + 1.0)
        self._ema = close if self._ema is None else alpha * close + (1.0 - alpha) * self._ema

        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        atr = self._atr.update(true_range)

        rsi: float | None = None
        if self._previous_close is not None:
            change = close - self._previous_close
            average_up = self._rsi_up.update(max(change, 0.0))
            average_down = self._rsi_down.update(max(-change, 0.0))
            if average_up is not None and average_down is not None:
                if average_down == 0.0:
                    rsi = 100.0
                elif average_up == 0.0:
                    rsi = 0.0
                else:
                    rsi = 100.0 - 100.0 / (1.0 + average_up / average_down)

        bull_level = self._ema + atr * self.multiplier if atr is not None else None
        bear_level = self._ema - atr * self.multiplier if atr is not None else None
        bull_cross = bool(
            price is not None
            and bull_level is not None
            and self._previous_price is not None
            and self._previous_bull_level is not None
            and price > bull_level
            and self._previous_price <= self._previous_bull_level
        )
        bear_cross = bool(
            price is not None
            and bear_level is not None
            and self._previous_price is not None
            and self._previous_bear_level is not None
            and bear_level > price
            and self._previous_bear_level <= self._previous_price
        )
        rsi_entry = bool(
            rsi is not None
            and self._previous_rsi is not None
            and rsi > self.rsi_cap
            and self._previous_rsi <= self.rsi_cap
        )
        rsi_exit = bool(
            rsi is not None
            and self._previous_rsi is not None
            and rsi < 50.0
            and self._previous_rsi >= 50.0
        )

        self._previous_close = close
        if price is not None:
            self._previous_price = price
        if bull_level is not None:
            self._previous_bull_level = bull_level
        if bear_level is not None:
            self._previous_bear_level = bear_level
        if rsi is not None:
            self._previous_rsi = rsi
        return bull_cross, bear_cross, rsi_entry, rsi_exit

    def reset(self) -> None:
        self._closes.clear()
        self._previous_close = None
        self._ema = None
        self._atr.reset()
        self._rsi_up.reset()
        self._rsi_down.reset()
        self._previous_price = None
        self._previous_bull_level = None
        self._previous_bear_level = None
        self._previous_rsi = None


class Rsi50EmaLongOnly(Strategy):
    """Long-only port of the executable FMZ RSI50/EMA Pine source.

    A long opens when SMA(2) crosses above the EMA plus ATR band and closes
    when the lower band crosses above SMA(2). The source computes RSI events,
    but its nested entry duplicates the same bar's long entry and its close
    targets an entry ID that is never created, so neither changes the position.
    The source defines no stop-loss or take-profit order.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``); the preset keeps the full 1.0 fraction at leverage 1 with a 1.0
    envelope. The source has no loss exit, so ``stop_loss_pct`` closes the long when a
    completed daily bar low breaches that distance below the actual average entry (also
    after a restart); a net position without a strategy position record is closed. Risk
    exits latch (cancel orders, reduce-only close) until flat with nothing pending; no entry
    on that path.
    """

    def __init__(self, config: Rsi50EmaLongOnlyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.multiplier < 0.0:
            raise ValueError("multiplier must be >= 0")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _PineSignalState(
            length=config.length,
            multiplier=config.multiplier,
            rsi_period=config.rsi_period,
            rsi_cap=config.rsi_cap,
        )
        self._exit_pending = False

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        bull_cross, bear_cross, _, _ = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return
        if bear_cross and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if bull_cross and not is_long:
            self._enter(bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool]:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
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
        self._exit_pending = False
        self._signals.reset()
