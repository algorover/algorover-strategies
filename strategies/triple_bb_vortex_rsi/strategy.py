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
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-bb-vortex-rsi"


class TripleBbVortexRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_stddev: PositiveFloat = 2.0
    vortex_period: PositiveInt = 14
    rsi_length: PositiveInt = 14
    overbought_level: PositiveFloat = 70.0
    oversold_level: PositiveFloat = 30.0
    warmup_days: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0223


class _PineRsi:
    """Wilder RSI with the SMA seed used by Pine's ta.rsi."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._previous: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        if self._previous is None:
            self._previous = close
            return

        change = close - self._previous
        self._previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                return
            self._average_gain = sum(self._seed_gains) / self.period
            self._average_loss = sum(self._seed_losses) / self.period
        else:
            weight = self.period - 1
            self._average_gain = (self._average_gain * weight + gain) / self.period
            self._average_loss = (self._average_loss * weight + loss) / self.period
        self.value = self._calculate(self._average_gain, self._average_loss)

    @staticmethod
    def _calculate(average_gain: float, average_loss: float) -> float:
        if average_loss == 0.0:
            return 100.0
        if average_gain == 0.0:
            return 0.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self._previous = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self.value = None


class _Vortex:
    """Rolling Vortex values matching the FMZ sum expressions."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._positive: deque[float] = deque(maxlen=period)
        self._negative: deque[float] = deque(maxlen=period)
        self._true_ranges: deque[float] = deque(maxlen=period)
        self.positive_value: float | None = None
        self.negative_value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.positive_value is not None and self.negative_value is not None

    def update(self, high: float, low: float, close: float) -> None:
        if self._previous_high is not None and self._previous_low is not None and self._previous_close is not None:
            self._positive.append(abs(high - self._previous_low))
            self._negative.append(abs(low - self._previous_high))
            self._true_ranges.append(
                max(high - low, abs(high - self._previous_close), abs(low - self._previous_close)),
            )
            if len(self._true_ranges) == self.period:
                denominator = sum(self._true_ranges)
                if denominator != 0.0:
                    self.positive_value = sum(self._positive) / denominator
                    self.negative_value = sum(self._negative) / denominator
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self._positive.clear()
        self._negative.clear()
        self._true_ranges.clear()
        self.positive_value = None
        self.negative_value = None


class TripleBbVortexRsi(Strategy):
    """Three-bar Bollinger breakout entries with Vortex and RSI filters.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the source fixed one
    ETH maps to ``order_fraction`` 0.01860175 (1 x median daily close 1860.175 USDT over
    2026-05-22..2026-08-20 / 100000 at leverage 1). The source has no loss exit; the
    added ``stop_loss_pct`` (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry (``avg_px_open``), then latches
    (cancel orders, keep closing) until flat with nothing pending; a position without a
    strategy record is closed the same way. Entries remain flat-only, as in the source.
    """

    def __init__(self, config: TripleBbVortexRsiConfig) -> None:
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
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.bollinger = BollingerBands(config.bb_length, config.bb_stddev)
        self.vortex = _Vortex(config.vortex_period)
        self.rsi = _PineRsi(config.rsi_length)
        self._completed_bands: deque[tuple[float, float, float]] = deque(maxlen=3)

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        entry_side = self._update_indicators(bar)
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not self._indicators_ready():
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        if is_long and close > self.bollinger.upper:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_short and close < self.bollinger.lower:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not is_long and not is_short and entry_side is not None:
            self._enter(entry_side, close)

    def _update_indicators(self, bar: Bar) -> OrderSide | None:
        """Update bar-close state and return BUY, SELL, or None."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.bollinger.update_raw(close, close, close)
        self.vortex.update(high, low, close)
        self.rsi.update(close)
        entry_side = self._entry_side(
            completed_bands=tuple(self._completed_bands),
            vortex_positive=self.vortex.positive_value,
            vortex_negative=self.vortex.negative_value,
            rsi_value=self.rsi.value,
            overbought_level=self.config.overbought_level,
            oversold_level=self.config.oversold_level,
        )
        if self.bollinger.initialized:
            self._completed_bands.append((close, self.bollinger.upper, self.bollinger.lower))
        return entry_side

    @staticmethod
    def _entry_side(
        *,
        completed_bands: tuple[tuple[float, float, float], ...],
        vortex_positive: float | None,
        vortex_negative: float | None,
        rsi_value: float | None,
        overbought_level: float,
        oversold_level: float,
    ) -> OrderSide | None:
        """Return the FMZ direction from three completed breakout bars."""
        if (
            len(completed_bands) != 3
            or vortex_positive is None
            or vortex_negative is None
            or rsi_value is None
        ):
            return None
        all_above = all(close > upper for close, upper, _ in completed_bands)
        if all_above and vortex_positive > 1.25 and vortex_negative < 0.7 and rsi_value > overbought_level:
            return OrderSide.SELL
        all_below = all(close < lower for close, _, lower in completed_bands)
        if all_below and vortex_positive < 0.7 and vortex_negative > 1.25 and rsi_value < oversold_level:
            return OrderSide.BUY
        return None

    def _indicators_ready(self) -> bool:
        return (
            self.bollinger.initialized
            and self.vortex.initialized
            and self.rsi.initialized
            and len(self._completed_bands) == 3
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self.vortex.reset()
        self.rsi.reset()
        self._completed_bands.clear()
        self._exit_pending = False
