from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-vortex-moving-average"


class DualVortexMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_vortex_period: PositiveInt = 15
    long_vortex_period: PositiveInt = 25
    vortex_power: PositiveFloat = 5.0
    short_ma_period: PositiveInt = 20
    long_ma_period: PositiveInt = 29
    vortex_stabilize: float = 1.0
    ma_stabilize: float = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualVortexMovingAverage(Strategy):
    """Trade crosses of the source's combined SMA and Vortex lines.

    This ports FMZ strategy 439969 from its executable PineScript. The source
    uses daily bars and simple moving averages. A bullish cross enters long and a
    bearish cross enters short.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the source's 100% of equity maps to order_fraction 1.0 at
    leverage 1). A reversal closes the open position reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualVortexMovingAverageConfig) -> None:
        super().__init__(config)
        if config.short_ma_period >= config.long_ma_period:
            raise ValueError("short_ma_period must be less than long_ma_period")
        if config.vortex_stabilize < 0.0 or config.ma_stabilize < 0.0:
            raise ValueError("stabilization values must be non-negative")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=3)
        self._lows: deque[float] = deque(maxlen=3)
        self._closes: deque[float] = deque(maxlen=int(config.long_ma_period))
        self._vmp: deque[float] = deque(maxlen=int(config.short_vortex_period))
        self._vmm: deque[float] = deque(maxlen=int(config.long_vortex_period))
        self._short_tr: deque[float] = deque(maxlen=int(config.short_vortex_period))
        self._long_tr: deque[float] = deque(maxlen=int(config.long_vortex_period))
        self._previous_spread: float | None = None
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        self._trade(signal, bar)

    def _trade(self, signal: int, bar: Bar) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal == 0 or self._has_pending():
            return
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> int:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_close = self._closes[-1] if self._closes else None

        if len(self._lows) == 3:
            self._vmp.append(abs(high - self._lows[0]))
        if self._highs:
            self._vmm.append(abs(low - self._highs[-1]))

        true_range = high - low
        if previous_close is not None:
            true_range = max(
                true_range,
                abs(high - previous_close),
                abs(low - previous_close),
            )
        self._short_tr.append(true_range)
        self._long_tr.append(true_range)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        if not self._is_initialized():
            return 0

        short_sma = sum(list(self._closes)[-int(self.config.short_ma_period) :]) / int(
            self.config.short_ma_period,
        )
        long_sma = sum(self._closes) / int(self.config.long_ma_period)
        power = float(self.config.vortex_power) / 10_000.0 * close
        short_vortex = sum(self._vmp) / sum(self._short_tr) * power
        long_vortex = sum(self._vmm) / sum(self._long_tr) * power

        vortex_percent = self.config.vortex_stabilize / 100.0
        ma_percent = self.config.ma_stabilize / 100.0
        short_v = (((short_sma - close) * vortex_percent + short_vortex) / 2.0) + close
        long_v = (((long_sma - close) * vortex_percent + long_vortex) / 2.0) + close
        short_ma = (((short_sma - close) * ma_percent + short_vortex) / 2.0) + close
        long_ma = (((long_sma - close) * ma_percent + long_vortex) / 2.0) + close
        spread = (short_v + short_ma - long_v - long_ma) / 2.0

        signal = self.cross_signal(self._previous_spread, spread)
        self._previous_spread = spread
        return signal

    def _is_initialized(self) -> bool:
        return bool(
            len(self._closes) == int(self.config.long_ma_period)
            and len(self._vmp) == int(self.config.short_vortex_period)
            and len(self._vmm) == int(self.config.long_vortex_period)
            and len(self._short_tr) == int(self.config.short_vortex_period)
            and len(self._long_tr) == int(self.config.long_vortex_period)
            and sum(self._short_tr) > 0.0
            and sum(self._long_tr) > 0.0
        )

    @staticmethod
    def cross_signal(previous_spread: float | None, current_spread: float) -> int:
        """Return 1 for a bullish cross, -1 for bearish, and 0 otherwise."""
        if previous_spread is None:
            return 0
        if current_spread > 0.0 and previous_spread <= 0.0:
            return 1
        if current_spread < 0.0 and previous_spread >= 0.0:
            return -1
        return 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._vmp.clear()
        self._vmm.clear()
        self._short_tr.clear()
        self._long_tr.clear()
        self._previous_spread = None
