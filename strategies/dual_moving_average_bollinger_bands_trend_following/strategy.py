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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-bollinger-bands-trend-following"

class DualMovingAverageBollingerBandsStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the long-only dual Bollinger Bands strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    trade_on_simple: bool = False
    trade_on_augmented: bool = True
    periods: PositiveInt = 20
    std_multiplier: PositiveFloat = 2.0
    max_spread_bb: PositiveFloat = 20000.0
    entry_source: str = "close"
    take_profit_band: str = "middle"
    stop_loss_percent: PositiveFloat = 3.0
    trailing: bool = False
    trailing_percent: PositiveFloat = 6.0
    sell_profit_only: bool = False
    initial_capital: PositiveFloat = 5000.0
    warmup_days: PositiveInt = 1
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class _BandState:
    """Maintain Pine-compatible SMA, EMA, and population deviation values."""

    def __init__(self, periods: int, multiplier: float) -> None:
        self.periods = periods
        self.multiplier = multiplier
        self.closes: deque[float] = deque(maxlen=periods)
        self.highs: deque[float] = deque(maxlen=periods)
        self.lows: deque[float] = deque(maxlen=periods)
        self.ema_close: float | None = None
        self.ema_high: float | None = None
        self.ema_low: float | None = None

    def update(self, close: float, high: float, low: float) -> dict[str, float] | None:
        """Return both band systems after enough bars have accumulated."""
        self.closes.append(close)
        self.highs.append(high)
        self.lows.append(low)
        if self.ema_close is None:
            self.ema_close = close
            self.ema_high = high
            self.ema_low = low
        else:
            alpha = 2.0 / (self.periods + 1.0)
            self.ema_close += alpha * (close - self.ema_close)
            self.ema_high += alpha * (high - self.ema_high)  # type: ignore[operator]
            self.ema_low += alpha * (low - self.ema_low)  # type: ignore[operator]

        if len(self.closes) < self.periods:
            return None

        simple_middle = sum(self.closes) / self.periods
        variance = sum((value - simple_middle) ** 2 for value in self.closes) / self.periods
        deviation = sqrt(variance) * self.multiplier
        return {
            "simple_middle": simple_middle,
            "simple_upper": simple_middle + deviation,
            "simple_lower": simple_middle - deviation,
            "augmented_middle": self.ema_close,
            "augmented_upper": self.ema_high + deviation,  # type: ignore[operator]
            "augmented_lower": self.ema_low - deviation,  # type: ignore[operator]
        }


class DualMovingAverageBollingerBandsStrategy(Strategy):
    """Buy below an enabled lower band and exit at its dynamic profit band.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the legacy whole-unit round(balance / close) sizing maps to
    ``order_fraction`` 1.0 of initial_capital x leverage. The source fixed stop
    (``stop_loss_percent`` below the signal close) falls back to the same percentage below
    the actual average entry when the signal stop is unknown (for example after a restart).
    Every full exit latches: cancel open orders and keep closing reduce-only until actually
    flat with nothing pending, with no entry on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, exit latch and
    average-entry stop fallback.
    """

    _VALID_SOURCES = {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"}

    def __init__(self, config: DualMovingAverageBollingerBandsStrategyConfig) -> None:
        super().__init__(config)
        if config.periods < 2:
            raise ValueError("periods must be at least 2")
        if config.entry_source not in self._VALID_SOURCES:
            raise ValueError("entry_source is unsupported")
        if config.take_profit_band not in {"middle", "opposite"}:
            raise ValueError("take_profit_band must be middle or opposite")
        if not config.trade_on_simple and not config.trade_on_augmented:
            raise ValueError("at least one band system must be enabled")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_percent < 100:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._bands = _BandState(config.periods, config.std_multiplier)
        self._stop_price = 0.0
        self._trailing_stop = 0.0
        self._exit_pending = False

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
            self._update_bands(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        bands = self._update_bands(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        if bands is None:
            if is_long and self._stop_hit(bar.low.as_double()):
                self._latch_exit(True)
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        entry_value = self._bar_source(bar, self.config.entry_source)
        if is_long:
            self._manage_position(bar, bands, entry_value)
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        if self._entry_signal(entry_value, bands):
            close = bar.close.as_double()
            self._stop_price = close * (1.0 - self.config.stop_loss_percent / 100.0)
            self._trailing_stop = 0.0
            self._submit_entry(close)

    def _update_bands(self, bar: Bar) -> dict[str, float] | None:
        return self._bands.update(
            close=bar.close.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
        )

    @staticmethod
    def _bar_source(bar: Bar, source: str) -> float:
        """Return a Pine input.source value derived from one OHLC bar."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        values = {
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "hl2": (high + low) / 2.0,
            "hlc3": (high + low + close) / 3.0,
            "hlcc4": (high + low + 2.0 * close) / 4.0,
            "ohlc4": (open_price + high + low + close) / 4.0,
        }
        return values[source]

    def _entry_signal(self, entry_value: float, bands: dict[str, float]) -> bool:
        """Preserve the source's inclusive lower-band and spread conditions."""
        simple = (
            self.config.trade_on_simple
            and entry_value <= bands["simple_lower"]
            and bands["simple_upper"] - bands["simple_lower"] < self.config.max_spread_bb
        )
        augmented = (
            self.config.trade_on_augmented
            and entry_value <= bands["augmented_lower"]
            and bands["augmented_upper"] - bands["augmented_lower"] < self.config.max_spread_bb
        )
        return simple or augmented

    def _profit_target(self, bands: dict[str, float]) -> float:
        """Use the augmented target when it is enabled, matching the default source path."""
        prefix = "augmented" if self.config.trade_on_augmented else "simple"
        suffix = "middle" if self.config.take_profit_band == "middle" else "upper"
        return bands[f"{prefix}_{suffix}"]

    @staticmethod
    def _exit_reason(
        *,
        low: float,
        high: float,
        target: float,
        fixed_stop: float,
        trailing_stop: float,
        sell_profit_only: bool,
        profitable: bool,
    ) -> str | None:
        """Return the source exit reason, with protective stops evaluated first."""
        if low <= fixed_stop:
            return "fixed_stop"
        if trailing_stop > 0.0 and low <= trailing_stop:
            return "trailing_stop"
        if high >= target and (not sell_profit_only or profitable):
            return "target"
        return None

    def _manage_position(self, bar: Bar, bands: dict[str, float], entry_value: float) -> None:
        if self.config.trailing:
            candidate = entry_value * (1.0 - self.config.trailing_percent / 100.0)
            self._trailing_stop = max(candidate, self._trailing_stop)
        target = self._profit_target(bands)
        profitable = bar.close.as_double() > self._average_entry_price()
        if self._stop_hit(bar.low.as_double()):
            self._latch_exit(True)
            return
        reason = self._exit_reason(
            low=bar.low.as_double(),
            high=bar.high.as_double(),
            target=target,
            fixed_stop=self._stop_price,
            trailing_stop=self._trailing_stop if self.config.trailing else 0.0,
            sell_profit_only=self.config.sell_profit_only,
            profitable=profitable,
        )
        if reason is not None:
            self._latch_exit(True)

    def _stop_hit(self, low: float) -> bool:
        """Source signal stop; falls back to the actual average entry when unknown."""
        if self._stop_price > 0.0:
            return low <= self._stop_price
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_percent))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._stop_price = 0.0
        self._trailing_stop = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _average_entry_price(self) -> float:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

    def _submit_entry(self, close: float) -> None:
        quantity = self._quantity(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bands = _BandState(self.config.periods, self.config.std_multiplier)
        self._stop_price = 0.0
        self._trailing_stop = 0.0
        self._exit_pending = False
