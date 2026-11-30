from __future__ import annotations

from datetime import timedelta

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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mtf-ma-rsi-trail"
MIN_STOP_LOSS_PCT = 0.1


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _EmaDiff:
    def __init__(self, fast: int, slow: int) -> None:
        self._fast = fast
        self._slow = slow
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        self._ema_fast = ema_next(self._ema_fast, src, self._fast)
        self._ema_slow = ema_next(self._ema_slow, src, self._slow)
        self.value = self._ema_fast - self._ema_slow
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None


class _MixedEmaDiff:
    """Pine ``mdma = ema(sh, fast) - ema(md, slow)`` — fast leg from short TF."""

    def __init__(self, fast: int, slow: int) -> None:
        self._fast = fast
        self._slow = slow
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None
        self.value: float | None = None

    def update_fast(self, src: float) -> None:
        self._ema_fast = ema_next(self._ema_fast, src, self._fast)

    def update_slow(self, src: float) -> None:
        self._ema_slow = ema_next(self._ema_slow, src, self._slow)
        if self._ema_fast is not None and self._ema_slow is not None:
            self.value = self._ema_fast - self._ema_slow

    @property
    def initialized(self) -> bool:
        return self.value is not None


class MtfMaRsiTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    mid_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    short_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    fast_length: PositiveInt = 21
    slow_length: PositiveInt = 34
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveInt = 60
    rsi_oversold: PositiveInt = 25
    trail_pct: PositiveFloat = 0.02
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfMaRsiTrail(Strategy):
    """MTF EMA spread plus RSI entries with percent trailing stop.

    FMZ index 3279 — Trend-Following-Strategy-Based-on-Multi-Timeframe-Moving-Average-and-RSI.md.
    Executable Pine: ``security`` 240/60/5-minute sources; ``lnma``/``mdma``/``shma`` are fast-slow
    EMA spreads (``mdma`` mixes short source with mid slow per source). Long when RSI>60 and all
    spreads>0; short when RSI<25 and all spreads<0 (Pine labels ``sell``/``buy`` inverted).
    ``strategy.exit`` 2% trail on both sides. Chart ``period: 1d``; native 4h/1h/5m feeds.

    2026-08-14: trail arms after ``trail_points`` profit (2% of bar close) then offsets 2% from
    favorable extreme, matching Pine ``strategy.exit`` rather than an immediate entry stop.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A reversal closes the open
    position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders. The trail
    only arms after profit, so a percent stop from the actual average entry
    (``stop_loss_pct``) is added; stop and trail exits latch: cancel open orders and
    keep closing reduce-only until actually flat. After a restart the trail reference
    is rebuilt from the average entry. Nautilus RSI is 0-1 while the thresholds use
    the Pine 0-100 scale; kept unchanged per owner decision.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, percent stop and exit latch.
    """

    def __init__(self, config: MtfMaRsiTrailConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        if not 0.001 <= float(config.trail_pct) < 1.0:
            raise ValueError("trail_pct must be in [0.001, 1)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.long_bar_type = BarType.from_str(f"{config.instrument_id}-{config.long_bar_spec}")
        self.mid_bar_type = BarType.from_str(f"{config.instrument_id}-{config.mid_bar_spec}")
        self.short_bar_type = BarType.from_str(f"{config.instrument_id}-{config.short_bar_spec}")
        fast = int(config.fast_length)
        slow = int(config.slow_length)
        self._ln_diff = _EmaDiff(fast, slow)
        self._md_diff = _MixedEmaDiff(fast, slow)
        self._sh_diff = _EmaDiff(fast, slow)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._entry_reference = 0.0
        self._trail_extreme: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (
            self.signal_bar_type,
            self.long_bar_type,
            self.mid_bar_type,
            self.short_bar_type,
        ):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.long_bar_type:
            self._ln_diff.update(data.close.as_double())
        elif data.bar_type == self.mid_bar_type:
            self._md_diff.update_slow(data.close.as_double())
        elif data.bar_type == self.short_bar_type:
            close = data.close.as_double()
            self._md_diff.update_fast(close)
            self._sh_diff.update(close)
        elif data.bar_type == self.signal_bar_type:
            self._rsi.update_raw(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.long_bar_type:
            self._ln_diff.update(bar.close.as_double())
            return
        if bar.bar_type == self.mid_bar_type:
            self._md_diff.update_slow(bar.close.as_double())
            return
        if bar.bar_type == self.short_bar_type:
            close = bar.close.as_double()
            self._md_diff.update_fast(close)
            self._sh_diff.update(close)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        signal = self._signal(close)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._entry_reference <= 0.0:
            # Restart without strategy state: rebuild the trail reference from the average entry.
            self._entry_reference = self._avg_entry()
            self._trail_extreme = None
        exit_hit = False
        if in_position and not self._exit_pending:
            exit_hit = self._stop_hit(high, low, is_long) or self._trail_hit(
                close, high, low, is_long,
            )
        if self._exit_pending or exit_hit:
            self._entry_reference = 0.0
            self._trail_extreme = None
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal == 0 or self._has_pending():
            return
        if signal == 1 and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif signal == -1 and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _signal(self, close: float) -> int:
        self._rsi.update_raw(close)
        if not self._ready():
            return 0
        rsi = float(self._rsi.value)
        lnma = self._ln_diff.value
        mdma = self._md_diff.value
        shma = self._sh_diff.value
        assert lnma is not None and mdma is not None and shma is not None
        # Nautilus RSI is 0-1; thresholds stay on the Pine 0-100 scale (owner decision).
        if (
            rsi > float(self.config.rsi_overbought)
            and lnma > 0.0
            and mdma > 0.0
            and shma > 0.0
        ):
            return 1
        if (
            rsi < float(self.config.rsi_oversold)
            and lnma < 0.0
            and mdma < 0.0
            and shma < 0.0
        ):
            return -1
        return 0

    def _trail_hit(self, close: float, high: float, low: float, is_long: bool) -> bool:
        """Pine ``strategy.exit`` trail: arms after ``trail_pct`` profit, trails the extreme."""
        if self._entry_reference <= 0.0:
            return False
        offset = close * float(self.config.trail_pct)
        if is_long:
            if self._trail_extreme is None:
                if high >= self._entry_reference + offset:
                    self._trail_extreme = high
            else:
                self._trail_extreme = max(self._trail_extreme, high)
            return self._trail_extreme is not None and low <= self._trail_extreme - offset
        if self._trail_extreme is None:
            if low <= self._entry_reference - offset:
                self._trail_extreme = low
        else:
            self._trail_extreme = min(self._trail_extreme, low)
        return self._trail_extreme is not None and high >= self._trail_extreme + offset

    def _ready(self) -> bool:
        return (
            self._rsi.initialized
            and self._ln_diff.initialized
            and self._md_diff.initialized
            and self._sh_diff.initialized
        )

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
        self._entry_reference = price
        self._trail_extreme = None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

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
        for bar_type in (
            self.signal_bar_type,
            self.long_bar_type,
            self.mid_bar_type,
            self.short_bar_type,
        ):
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        fast = int(self.config.fast_length)
        slow = int(self.config.slow_length)
        self._ln_diff = _EmaDiff(fast, slow)
        self._md_diff = _MixedEmaDiff(fast, slow)
        self._sh_diff = _EmaDiff(fast, slow)
        self._rsi.reset()
        self._entry_reference = 0.0
        self._trail_extreme = None
