from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import exp, sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import RelativeStrengthIndex, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "gaussian-weighted-stoch-rsi-upper-long"


class _GaussianWindow:
    """Fixed-length Gaussian-weighted mean and weighted standard deviation."""

    def __init__(self, length: int) -> None:
        half = (length - 1) / 2.0
        denom = (length / 6.0) ** 2
        raw: list[float] = []
        for index in range(length):
            offset = index - half
            raw.append(exp(-(offset * offset) / (2.0 * denom)))
        total = sum(raw)
        self._weights = tuple(value / total for value in raw)
        self._values: deque[float] = deque(maxlen=length)

    def update(self, value: float) -> tuple[float, float] | None:
        self._values.append(value)
        if len(self._values) < len(self._weights):
            return None
        # Pine source[0] is the current bar; deque is oldest-first → reverse to match.
        window = tuple(reversed(self._values))
        mean = sum(sample * weight for sample, weight in zip(window, self._weights, strict=True))
        variance = sum(
            weight * (sample - mean) ** 2
            for sample, weight in zip(window, self._weights, strict=True)
        )
        return mean, sqrt(variance)


class GaussianWeightedStochRsiUpperLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    gaussian_length: PositiveInt = 20
    channel_multiplier: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class GaussianWeightedStochRsiUpperLong(Strategy):
    """Gaussian-weighted channel upper hold with StochRSI confirmation (long only).

    FMZ index 5705. Pine: long when ``close > gaussUpper`` and ``k > d``; close when
    ``close < gaussUpper``. Channel uses Gaussian-weighted mean/std (not Ehlers poles).
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-21: align Gaussian weights with Pine ``source[i]`` (newest-first).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar low breaches the percentage below the actual
    average entry price (read from the cache every bar, so it also covers a restart), then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: GaussianWeightedStochRsiUpperLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._gaussian = _GaussianWindow(int(config.gaussian_length))
        self.rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        hist = int(config.stoch_length) + int(config.smooth_k) + int(config.smooth_d) + 5
        self._rsi_hist: deque[float] = deque(maxlen=hist)
        self._k_raw: deque[float] = deque(maxlen=int(config.smooth_k))
        self._k_values: deque[float] = deque(maxlen=int(config.smooth_d) + 5)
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
        state = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit():
                return
            is_long = False
        if state is None or self._has_pending():
            return
        upper, k, d = state
        close = bar.close.as_double()
        if is_long and close < upper:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not is_long and close > upper and k > d:
            self._enter(OrderSide.BUY, close)

    def _advance(
        self, bar: Bar, *, trade: bool
    ) -> tuple[float, float, float] | None:
        close = bar.close.as_double()
        self.rsi.update_raw(close)
        if self.rsi.initialized:
            self._rsi_hist.append(self.rsi.value)
            raw = self._raw_stoch()
            if raw is not None:
                self._k_raw.append(raw)
                k = self._smooth_k()
                if k is not None:
                    self._k_values.append(k)
        channel = self._gaussian.update(close)
        k = self._k_values[-1] if self._k_values else None
        d = self._smooth_d()
        if channel is None or k is None or d is None:
            return None
        mean, std = channel
        upper = mean + float(self.config.channel_multiplier) * std
        if not trade:
            return None
        return upper, k, d

    def _raw_stoch(self) -> float | None:
        length = int(self.config.stoch_length)
        if len(self._rsi_hist) < length:
            return None
        window = list(self._rsi_hist)[-length:]
        lowest, highest = min(window), max(window)
        if highest == lowest:
            return 50.0
        return 100.0 * (window[-1] - lowest) / (highest - lowest)

    def _smooth_k(self) -> float | None:
        length = int(self.config.smooth_k)
        if len(self._k_raw) < length:
            return None
        values = list(self._k_raw)[-length:]
        return sum(values) / len(values)

    def _smooth_d(self) -> float | None:
        length = int(self.config.smooth_d)
        if len(self._k_values) < length:
            return None
        values = list(self._k_values)[-length:]
        return sum(values) / len(values)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        """Completed-bar loss exit from the actual average entry price (restart safe)."""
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

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity


    def on_stop(self) -> None:
        self._exit_pending = False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._gaussian._values.clear()
        self.rsi.reset()
        self._rsi_hist.clear()
        self._k_raw.clear()
        self._k_values.clear()
