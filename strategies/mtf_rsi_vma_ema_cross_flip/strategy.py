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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-rsi-vma-ema-cross-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _RsiVwmaSlot:
    def __init__(self, rsi_period: int, vma_period: int) -> None:
        self._rsi = RelativeStrengthIndex(rsi_period, ma_type=MovingAverageType.WILDER)
        self._rsi_vals: deque[float] = deque(maxlen=vma_period)
        self._vols: deque[float] = deque(maxlen=vma_period)
        self.value: float | None = None

    def update(self, bar: Bar) -> None:
        self._rsi.update_raw(bar.close.as_double())
        if not self._rsi.initialized:
            return
        self._rsi_vals.append(float(self._rsi.value) * 100.0)
        self._vols.append(bar.volume.as_double())
        if len(self._rsi_vals) < self._rsi_vals.maxlen:
            return
        vol_sum = sum(self._vols)
        if vol_sum <= 0.0:
            return
        self.value = sum(r * v for r, v in zip(self._rsi_vals, self._vols)) / vol_sum

    def reset(self) -> None:
        self._rsi.reset()
        self._rsi_vals.clear()
        self._vols.clear()
        self.value = None


class MtfRsiVmaEmaCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    aux_bar_specs: tuple[str, ...] = (
        "1-MINUTE-LAST-EXTERNAL",
        "5-MINUTE-LAST-EXTERNAL",
        "15-MINUTE-LAST-EXTERNAL",
        "30-MINUTE-LAST-EXTERNAL",
        "1-HOUR-LAST-EXTERNAL",
    )
    rsi_period: PositiveInt = 15
    vma_period: PositiveInt = 15
    fast_ema_length: PositiveInt = 100
    slow_ema_length: PositiveInt = 150
    long_stop_loss_pct: PositiveFloat = 0.10
    allow_short: bool = False
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class MtfRsiVmaEmaCrossFlip(Strategy):
    """Multi-timeframe RSI-VWMA blend with dual EMA crossover.

    FMZ index 4055 (Multi-Timeframe-RSI-Moving-Average-Crossover-Strategy.md).
    Eight Pine slots (1/5/15/30/45/60m) collapse to five supported feeds; 45m
    remapped to 1-HOUR (Binance no 45m); duplicate 15m and 1h slots keep /8 weight.
    Long on fast EMA cross above slow; optional short on crossunder; 10% long stop.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    2026-08-18: fix signal bar also in aux specs — update slot then run signal path.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The source 10% long stop is now measured
    from the actual average entry on every completed bar (also after a restart) and
    applies symmetrically to the optional ``allow_short`` side; a net position without a
    strategy position record is closed. Risk exits latch until flat with nothing pending.
    With ``allow_short`` a reversal closes reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending.
    """

    def __init__(self, config: MtfRsiVmaEmaCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.long_stop_loss_pct < 1.0:
            raise ValueError("long_stop_loss_pct must be at least 0.001 and below 1")
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        rsi_len = int(config.rsi_period)
        vma_len = int(config.vma_period)
        slot_1m = _RsiVwmaSlot(rsi_len, vma_len)
        slot_5m = _RsiVwmaSlot(rsi_len, vma_len)
        slot_15m = _RsiVwmaSlot(rsi_len, vma_len)
        slot_30m = _RsiVwmaSlot(rsi_len, vma_len)
        slot_1h = _RsiVwmaSlot(rsi_len, vma_len)
        self._slot_by_spec: dict[str, _RsiVwmaSlot] = {
            "1-MINUTE-LAST-EXTERNAL": slot_1m,
            "5-MINUTE-LAST-EXTERNAL": slot_5m,
            "15-MINUTE-LAST-EXTERNAL": slot_15m,
            "30-MINUTE-LAST-EXTERNAL": slot_30m,
            "1-HOUR-LAST-EXTERNAL": slot_1h,
        }
        self._weighted_slots: list[_RsiVwmaSlot] = [
            slot_1m,
            slot_5m,
            slot_15m,
            slot_15m,
            slot_15m,
            slot_30m,
            slot_1h,
            slot_1h,
        ]
        self._aux_bar_types = [
            _derive_bar_type(config.instrument_id, spec) for spec in config.aux_bar_specs
        ]
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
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
        for bar_type in self._aux_bar_types:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        spec = self._spec_for_bar_type(data.bar_type)
        if spec is not None:
            self._slot_by_spec[spec].update(data)
        if data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        spec = self._spec_for_bar_type(bar.bar_type)
        if spec is not None:
            self._slot_by_spec[spec].update(bar)
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        signals = self._advance_signal(bar, trade=True)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        if signals["long"] and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signals["exit_long"] and is_long:
            if signals["short"] and self.config.allow_short:
                self._flip(OrderSide.SELL, close)
            else:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif signals["short"] and self.config.allow_short and not is_short:
            self._enter(OrderSide.SELL, close)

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
        pct = float(self.config.long_stop_loss_pct) * 100.0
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

    def _spec_for_bar_type(self, bar_type: BarType) -> str | None:
        for spec, slot_bar_type in zip(self.config.aux_bar_specs, self._aux_bar_types):
            if bar_type == slot_bar_type:
                return spec
        return None

    def _blend(self) -> float | None:
        values = [slot.value for slot in self._weighted_slots]
        if any(v is None for v in values):
            return None
        return sum(values) / 8.0  # type: ignore[arg-type]

    def _advance_signal(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        blend = self._blend()
        if blend is None:
            return None
        self._fast.update_raw(blend)
        self._slow.update_raw(blend)
        if not self._fast.initialized or not self._slow.initialized:
            return None

        fast = float(self._fast.value)
        slow = float(self._slow.value)
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._prev_fast = fast
        self._prev_slow = slow

        if not trade or prev_fast is None or prev_slow is None:
            return None

        long_sig = _crossed_over(prev_fast, prev_slow, fast, slow)
        short_sig = _crossed_under(prev_fast, prev_slow, fast, slow)
        return {"long": long_sig, "short": short_sig, "exit_long": short_sig}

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
        self.unsubscribe_bars(self.signal_bar_type)
        for bar_type in self._aux_bar_types:
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        for slot in self._slot_by_spec.values():
            slot.reset()
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._exit_pending = False
        self._deferred_entry = None
