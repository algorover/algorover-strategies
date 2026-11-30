from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vortex-tsi-trend"


class _Ema:
    """Pine-compatible recursive EMA seeded by its first available value."""

    def __init__(self, length: int) -> None:
        self._alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


def _combined_crosses(
    previous_tsi: float,
    previous_tsi_signal: float,
    tsi: float,
    tsi_signal: float,
    previous_vip: float,
    previous_vim: float,
    vip: float,
    vim: float,
) -> tuple[bool, bool]:
    """Return simultaneous bullish and bearish TSI/Vortex cross signals."""
    tsi_long = previous_tsi <= previous_tsi_signal and tsi > tsi_signal
    tsi_short = previous_tsi >= previous_tsi_signal and tsi < tsi_signal
    vi_long = previous_vip <= previous_vim and vip > vim
    vi_short = previous_vip >= previous_vim and vip < vim
    return tsi_long and vi_long, tsi_short and vi_short


class _SignalEngine:
    """Calculate simultaneous Vortex/TSI crosses and delayed exit signals."""

    def __init__(
        self,
        tsi_long: int,
        tsi_short: int,
        tsi_signal: int,
        vortex_period: int,
        close_after_bars: int,
    ) -> None:
        self._pc_long = _Ema(tsi_long)
        self._pc_short = _Ema(tsi_short)
        self._abs_long = _Ema(tsi_long)
        self._abs_short = _Ema(tsi_short)
        self._tsi_signal = _Ema(tsi_signal)
        self._vmp: deque[float] = deque(maxlen=vortex_period)
        self._vmm: deque[float] = deque(maxlen=vortex_period)
        self._tr: deque[float] = deque(maxlen=vortex_period)
        self._long_history: deque[bool] = deque()
        self._short_history: deque[bool] = deque()
        self._close_after_bars = close_after_bars
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_tsi: float | None = None
        self._prev_tsi_signal: float | None = None
        self._prev_vip: float | None = None
        self._prev_vim: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool, bool, bool]:
        """Return open-long, close-long, open-short, and close-short flags."""
        open_long = False
        open_short = False
        tsi: float | None = None
        tsi_signal: float | None = None

        if self._prev_close is not None:
            change = close - self._prev_close
            smooth_pc = self._pc_short.update(self._pc_long.update(change))
            smooth_abs = self._abs_short.update(self._abs_long.update(abs(change)))
            tsi = 0.0 if smooth_abs == 0.0 else 100.0 * smooth_pc / smooth_abs
            tsi_signal = self._tsi_signal.update(tsi)

        vip: float | None = None
        vim: float | None = None
        if self._prev_high is not None and self._prev_low is not None and self._prev_close is not None:
            self._vmp.append(abs(high - self._prev_low))
            self._vmm.append(abs(low - self._prev_high))
            self._tr.append(max(high - low, abs(high - self._prev_close), abs(low - self._prev_close)))
            if len(self._tr) == self._tr.maxlen:
                true_range = sum(self._tr)
                if true_range != 0.0:
                    vip = sum(self._vmp) / true_range
                    vim = sum(self._vmm) / true_range

        if (
            tsi is not None
            and tsi_signal is not None
            and vip is not None
            and vim is not None
            and self._prev_tsi is not None
            and self._prev_tsi_signal is not None
            and self._prev_vip is not None
            and self._prev_vim is not None
        ):
            open_long, open_short = _combined_crosses(
                self._prev_tsi,
                self._prev_tsi_signal,
                tsi,
                tsi_signal,
                self._prev_vip,
                self._prev_vim,
                vip,
                vim,
            )

        close_long = self._delay(self._long_history, open_long)
        close_short = self._delay(self._short_history, open_short)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if tsi is not None and tsi_signal is not None:
            self._prev_tsi = tsi
            self._prev_tsi_signal = tsi_signal
        if vip is not None and vim is not None:
            self._prev_vip = vip
            self._prev_vim = vim
        return open_long, close_long, open_short, close_short

    def _delay(self, history: deque[bool], signal: bool) -> bool:
        history.append(signal)
        if len(history) <= self._close_after_bars:
            return False
        return history.popleft()

    def reset(self) -> None:
        self._pc_long.reset()
        self._pc_short.reset()
        self._abs_long.reset()
        self._abs_short.reset()
        self._tsi_signal.reset()
        self._vmp.clear()
        self._vmm.clear()
        self._tr.clear()
        self._long_history.clear()
        self._short_history.clear()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._prev_tsi = None
        self._prev_tsi_signal = None
        self._prev_vip = None
        self._prev_vim = None


class VortexTsiTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tsi_long: PositiveInt = 25
    tsi_short: PositiveInt = 13
    tsi_signal: PositiveInt = 13
    vortex_period: PositiveInt = 14
    close_after_bars: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 3


class VortexTsiTrend(Strategy):
    """Trade simultaneous Vortex and True Strength Index crossovers.

    A simultaneous bullish cross opens or reverses to long, while a simultaneous
    bearish cross opens or reverses to short. Each entry signal also closes its
    matching position after ``close_after_bars``, matching the indexed Pine
    conditions. The source uses hourly bars and has no price-based stops.
    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap; a reversal closes reduce-only first and opens the new side once
    flat (no doubled reversal order). ``stop_loss_pct`` (not in the source) exits from the
    actual average fill with a latch.
    """

    def __init__(self, config: VortexTsiTrendConfig) -> None:
        super().__init__(config)
        if int(config.vortex_period) < 2:
            raise ValueError("vortex_period must be at least 2")
        if int(config.close_after_bars) > 50:
            raise ValueError("close_after_bars must be at most 50")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalEngine(
            int(config.tsi_long),
            int(config.tsi_short),
            int(config.tsi_signal),
            int(config.vortex_period),
            int(config.close_after_bars),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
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
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        open_long, close_long, open_short, close_short = signals
        closing = (close_long and is_long) or (close_short and is_short)
        held_long = is_long and not closing
        held_short = is_short and not closing
        price = bar.close.as_double()
        side = None
        if open_long and not held_long:
            side = OrderSide.BUY
        elif open_short and not held_short:
            side = OrderSide.SELL
        if closing or (side is not None and (is_long or is_short)):
            # Close (delayed exit or reversal) first; any new side opens only once actually
            # flat with nothing pending, replacing the source's doubled reversal order.
            self._deferred_entry = (side, price) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        result = self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        return result if trade else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._signals.reset()
