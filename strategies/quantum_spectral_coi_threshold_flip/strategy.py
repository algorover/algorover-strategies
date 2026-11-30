from __future__ import annotations

import math
from collections import deque
from datetime import timedelta
from statistics import stdev

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "quantum-spectral-coi-threshold-flip"


class QuantumSpectralCoiThresholdFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 50
    ema_fast_length: PositiveInt = 20
    ema_slow_length: PositiveInt = 50
    quantum_weight: PositiveFloat = 20.0
    economic_weight: PositiveFloat = 30.0
    statistical_weight: PositiveFloat = 20.0
    lyapunov_weight: PositiveFloat = 10.0
    bullish_threshold: PositiveFloat = 70.0
    bearish_threshold: PositiveFloat = 30.0
    neutral_level: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class QuantumSpectralCoiThresholdFlip(Strategy):
    """Composite outlook index threshold entries with neutral-line exits.

    FMZ index 3678 (Quantum-Spectral-Momentum-Trading-Strategy-with-Multi-Component-Analysis.md).
    Pine ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Long when COI > 70, short when COI < 30;
    exit long when COI < 50 (Pine ``strategy.exit`` stop=low approximated as market close on
    neutral breach), exit short when COI > 50. COI blends quantum, economic, statistical, and
    Lyapunov components with Pine default weights. Managed ``order_fraction`` replaces Pine sizing.
    Review 2026-08-17: use sample ``stdev`` to match Pine ``ta.stdev``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal (or an entry on the bar
    of a neutral-line exit) closes reduce-only first and opens only in ``on_position_closed`` once flat with nothing pending. The source
    has no loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position without
    a strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: QuantumSpectralCoiThresholdFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        sma_len = int(config.sma_length)
        self._closes: deque[float] = deque(maxlen=sma_len)
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._lyapunov_sma = SimpleMovingAverage(sma_len)
        self._prev_coi: float | None = None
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
        state = self._advance(bar, trade=True)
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
        if state is None or self._has_pending():
            return

        coi = state["coi"]
        prev_coi = state["prev_coi"]
        close = bar.close.as_double()
        neutral = float(self.config.neutral_level)

        closing = False
        if is_long and prev_coi is not None and prev_coi >= neutral and coi < neutral:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            closing = True
        if is_short and prev_coi is not None and prev_coi <= neutral and coi > neutral:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            closing = True

        if coi > float(self.config.bullish_threshold):
            if is_short:
                self._flip(OrderSide.BUY, close)
            elif not is_long:
                self._open_or_defer(OrderSide.BUY, close, closing)
        elif coi < float(self.config.bearish_threshold):
            if is_long:
                self._flip(OrderSide.SELL, close)
            elif not is_short:
                self._open_or_defer(OrderSide.SELL, close, closing)

    def _open_or_defer(self, side: OrderSide, price: float, closing: bool) -> None:
        """After a same-bar neutral exit, open only once that close has filled."""
        if closing:
            self._deferred_entry = (side, price)
        else:
            self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | None] | None:
        close = bar.close.as_double()
        prev_coi = self._prev_coi
        self._closes.append(close)
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        sma_len = int(self.config.sma_length)
        if len(self._closes) < sma_len or not self._ema_fast.initialized or not self._ema_slow.initialized:
            return None

        sma_price = sum(self._closes) / len(self._closes)
        stdev_price = stdev(self._closes) if len(self._closes) >= 2 else 0.0
        if stdev_price <= 0.0:
            z = 0.0
        else:
            z = (close - sma_price) / stdev_price

        quantum = math.exp(-0.5 * z * z) * (1.0 + math.sin((math.pi / 2.0) * z))
        ema_fast = self._ema_fast.value
        ema_slow = self._ema_slow.value
        if ema_slow <= 0.0 or ema_fast <= 0.0:
            economic = 0.0
        else:
            economic = math.log(ema_fast / ema_slow)

        lyap_input = math.log(max(1e-10, abs(economic + quantum)))
        self._lyapunov_sma.update_raw(lyap_input)
        if not self._lyapunov_sma.initialized:
            return None
        lyapunov = self._lyapunov_sma.value

        coi = (
            50.0
            + float(self.config.quantum_weight) * (quantum - 1.0)
            + float(self.config.economic_weight) * economic
            + float(self.config.statistical_weight) * z
            + float(self.config.lyapunov_weight) * lyapunov
        )
        self._prev_coi = coi
        if not trade:
            return None
        return {"coi": coi, "prev_coi": prev_coi}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._lyapunov_sma.reset()
        self._prev_coi = None
        self._exit_pending = False
        self._deferred_entry = None
