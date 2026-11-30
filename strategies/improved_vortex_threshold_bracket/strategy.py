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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "improved-vortex-threshold-bracket"


def bracket_levels(side: int, average_entry: float, stop_pct: float, take_pct: float) -> tuple[float, float]:
    """Return (stop, take-profit) prices anchored to the actual average fill."""
    if side == 1:
        return average_entry * (1.0 - stop_pct / 100.0), average_entry * (1.0 + take_pct / 100.0)
    return average_entry * (1.0 + stop_pct / 100.0), average_entry * (1.0 - take_pct / 100.0)


def stop_breached(side: int, average_entry: float | None, high: float, low: float, stop_pct: float) -> bool:
    """Source percent stop from the actual average fill, scaled by 100; unknown entry fails closed."""
    if side == 0:
        return False
    if average_entry is None or average_entry <= 0.0:
        return True
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_pct)
    return high * 100.0 >= average_entry * (100.0 + stop_pct)


def _true_range(high: float, low: float, prev_close: float | None) -> float:
    if prev_close is None:
        return high - low
    return max(high - low, abs(high - prev_close), abs(low - prev_close))


class _PineEma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, sample: float) -> float | None:
        if self.value is None:
            self._seed.append(sample)
            if len(self._seed) < self._length:
                return None
            self.value = sum(self._seed) / self._length
            return self.value
        alpha = 2.0 / (self._length + 1.0)
        self.value = alpha * sample + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class ImprovedVortexThresholdBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vortex_period: PositiveInt = 300
    ema_length: PositiveInt = 7
    threshold: PositiveFloat = 16.2
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_long_pct: PositiveFloat = 2.5
    take_profit_long_pct: PositiveFloat = 1.5
    stop_loss_short_pct: PositiveFloat = 2.5
    take_profit_short_pct: PositiveFloat = 1.7
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ImprovedVortexThresholdBracket(Strategy):
    """Threshold-gated EMA-smoothed Vortex with percent brackets and zero-cross flat.

    FMZ index 3439 (Quantitative-Trading-Strategy-Based-on-Improved-Vortex-Indicator.md).
    Executable Pine: VIP/VIM from rolling VMP/VMM over summed ATR(1); EMA-smooth ratios;
    long on ``crossover(VIP-VIM, threshold/100)``; short on
    ``crossunder(VIP-VIM, -threshold/100)``; ``cross(VIP-VIM,0)`` closes all; percent
    ``strategy.exit`` brackets refresh from position average. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime (Strategy Refactor V3): the legacy balance x notional_fraction
    sizing (which replaced Pine 10% equity) maps to ``order_fraction`` of
    ``initial_capital`` x ``leverage`` through the shared ``capital_fraction_decision``
    with the Runtime exposure snapshot. Reversals close reduce-only first and open
    only once flat with nothing pending. The source stop-loss leg, recomputed from
    the actual average fill on every completed bar (so it survives a restart),
    latches a reduce-only exit until flat with no pending orders.
    """

    def __init__(self, config: ImprovedVortexThresholdBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        for name in ("stop_loss_long_pct", "stop_loss_short_pct"):
            if not 0.1 <= float(getattr(config, name)) < 100.0:
                raise ValueError(f"{name} must be in [0.1, 100)")
        period = int(config.vortex_period)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._vmp: deque[float] = deque(maxlen=period)
        self._vmm: deque[float] = deque(maxlen=period)
        self._str: deque[float] = deque(maxlen=period)
        self._vip_ema = _PineEma(int(config.ema_length))
        self._vim_ema = _PineEma(int(config.ema_length))
        self._prev_diff: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None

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
        if not self._exit_pending and self._has_pending():
            return

        signals = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        avg = self._entry_avg()
        # Source stop-loss leg from the actual average fill; runs before signal readiness.
        if self._exit_pending or stop_breached(side, avg, high, low, self._stop_pct(side)):
            self._latch_risk_exit(side)
            return
        if side != 0:
            self._pending_reversal = 0
        if signals is None:
            return

        long_sig, short_sig, close_sig, _, _ = signals
        closing = False
        if side != 0 and avg is not None and self._take_profit_hit(side, avg, high, low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            closing = True

        # A same-bar take profit makes the source treat the position as flat.
        effective = 0 if closing else side
        target = 0
        if long_sig and self.config.allow_long and effective != 1:
            target = 1
        elif short_sig and self.config.allow_short and effective != -1:
            target = -1
        if target != 0:
            if side != 0:
                # Close-then-open reversal (or re-entry after a same-bar take profit):
                # the new side is sized only once flat with nothing pending.
                self._pending_reversal = target
                if not closing:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._pending_reversal = 0
            self._enter(OrderSide.BUY if target == 1 else OrderSide.SELL, close)
            return
        if close_sig and side != 0 and not closing:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _stop_pct(self, side: int) -> float:
        if side == 1:
            return float(self.config.stop_loss_long_pct)
        return float(self.config.stop_loss_short_pct)

    def _take_profit_hit(self, side: int, avg: float, high: float, low: float) -> bool:
        if side == 1:
            _, take = bracket_levels(1, avg, float(self.config.stop_loss_long_pct), float(self.config.take_profit_long_pct))
            return high >= take
        _, take = bracket_levels(-1, avg, float(self.config.stop_loss_short_pct), float(self.config.take_profit_short_pct))
        return low <= take

    def _latch_risk_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        """Open the pending reversal once the reduce-only close has flattened the account."""
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._enter(OrderSide.BUY if target == 1 else OrderSide.SELL, self._last_close)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_high = self._prev_high
        prev_low = self._prev_low
        if prev_high is None or prev_low is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return None

        vmp = abs(high - prev_low)
        vmm = abs(low - prev_high)
        atr1 = _true_range(high, low, self._prev_close)
        period = int(self.config.vortex_period)
        self._vmp.append(vmp)
        self._vmm.append(vmm)
        self._str.append(atr1)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

        if len(self._vmp) < period:
            return None

        str_sum = sum(self._str)
        if str_sum <= 0.0:
            return None

        vip = self._vip_ema.update(sum(self._vmp) / str_sum)
        vim = self._vim_ema.update(sum(self._vmm) / str_sum)
        if vip is None or vim is None:
            return None

        diff = vip - vim
        prev_diff = self._prev_diff
        long_sig = short_sig = close_sig = False
        if prev_diff is not None and trade:
            thresh = float(self.config.threshold) / 100.0
            long_sig = prev_diff <= thresh and diff > thresh
            short_sig = prev_diff >= -thresh and diff < -thresh
            close_sig = (prev_diff <= 0.0 < diff) or (prev_diff >= 0.0 > diff)
        self._prev_diff = diff

        if not trade:
            return None
        return long_sig, short_sig, close_sig, high, low

    def _entry_avg(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._vmp.clear()
        self._vmm.clear()
        self._str.clear()
        self._vip_ema.reset()
        self._vim_ema.reset()
        self._prev_diff = None
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
