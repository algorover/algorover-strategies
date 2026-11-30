from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

from collections import deque
from dataclasses import dataclass

STRATEGY_SLUG = "htf-candle-range-breakout-bracket-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


@dataclass(frozen=True)
class _Ohlc:
    high: float
    low: float
    close: float


class HtfCandleRangeBreakoutBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    stop_loss_multiplier: PositiveFloat = 1.5
    use_volume_filter: bool = False
    volume_threshold: PositiveFloat = 1.5
    volume_ma_length: PositiveInt = 20
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HtfCandleRangeBreakoutBracketFlip(Strategy):
    """Candle range theory breakout with dynamic bracket targets.

    FMZ index 5723 (Advanced-Multi-Timeframe-Range-Breakout-Trading-Strategy.md).
    HTF (4h) tracks prior two highs/lows and sets trigger/target/stop; chart (6h)
    entries fire on trigger break. Pine ``period: 6h`` + HTF ``240`` →
    ``6-HOUR-LAST-EXTERNAL`` chart + ``4-HOUR-LAST-EXTERNAL`` HTF. Volume filter
    defaults off per Pine. Review 2026-08-21: restore dual-TF (was wrongly collapsed
    to 4h-only).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite breakout closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The source structural stop/target brackets are fixed when the
    entry order is submitted; a completed chart bar touching either cancels open orders
    and closes reduce-only through a latch until flat with nothing pending. The structural
    stop cannot be rebuilt after a restart, so a position without bracket state or without
    a strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart protection.
    """

    def __init__(self, config: HtfCandleRangeBreakoutBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_multiplier < 0.1:
            raise ValueError("stop_loss_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._last_htf: _Ohlc | None = None
        self._volumes: deque[float] = deque(maxlen=int(config.volume_ma_length))
        self._h1: float | None = None
        self._l1: float | None = None
        self._h2: float | None = None
        self._l2: float | None = None
        self._prev_close: float | None = None
        self._setup_type: str | None = None
        self._trigger_level: float | None = None
        self._target_level: float | None = None
        self._stop_level: float | None = None
        self._vol_ok = True
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._entry_levels: tuple[float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.htf_bar_type:
                self._advance_htf(data)
            elif data.bar_type == self.signal_bar_type:
                self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        long_entry, short_entry = self._advance_signal(bar, trade=True)
        side = OrderSide.BUY if long_entry else OrderSide.SELL if short_entry else None
        # Snapshot this bar's source bracket levels for an entry (immediate or deferred).
        self._entry_levels = (
            (self._stop_level, self._target_level)
            if self._stop_level is not None and self._target_level is not None
            else None
        )
        self._act(side, bar)

    def _advance_htf(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._volumes.append(volume)

        if self._last_htf is not None:
            prev = self._last_htf
            self._h1 = self._h2
            self._l1 = self._l2
            self._h2 = prev.high
            self._l2 = prev.low
            self._prev_close = prev.close
            if (
                self._h1 is not None
                and self._l1 is not None
                and self._h2 is not None
                and self._l2 is not None
                and self._prev_close is not None
            ):
                mult = float(self.config.stop_loss_multiplier)
                if self._h2 > self._h1 and self._prev_close < self._h1:
                    self._setup_type = "short"
                    self._trigger_level = self._l2
                    self._target_level = self._l1
                    self._stop_level = self._h2 + (self._h2 - self._l1) * mult
                elif self._l2 < self._l1 and self._prev_close > self._l1:
                    self._setup_type = "long"
                    self._trigger_level = self._h2
                    self._target_level = self._h1
                    self._stop_level = self._l2 - (self._h1 - self._l2) * mult
                else:
                    self._setup_type = None
                    self._trigger_level = None
                    self._target_level = None
                    self._stop_level = None

        self._last_htf = _Ohlc(high, low, close)

        if self.config.use_volume_filter and len(self._volumes) >= int(self.config.volume_ma_length):
            avg_vol = sum(self._volumes) / len(self._volumes)
            self._vol_ok = volume > avg_vol * float(self.config.volume_threshold)
        else:
            self._vol_ok = True

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_entry = (
            self._setup_type == "long"
            and self._trigger_level is not None
            and high > self._trigger_level
            and self._vol_ok
        )
        short_entry = (
            self._setup_type == "short"
            and self._trigger_level is not None
            and low < self._trigger_level
            and self._vol_ok
        )
        if not trade:
            return False, False
        return long_entry, short_entry

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source bracket check; missing state cannot be rebuilt, so it forces an exit."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or self._stop_price <= 0.0:
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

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
        if self._entry_levels is not None:
            self._stop_price, self._take_profit_price = self._entry_levels
        return True

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    # --- Strategy Refactor V3 order handling ------------------------------------------

    def _act(self, side: OrderSide | None, bar: Bar) -> None:
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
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
        if side is None or self._has_pending():
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._last_htf = None
        self._volumes.clear()
        self._setup_type = None
        self._trigger_level = None
        self._target_level = None
        self._stop_level = None
        self._vol_ok = True
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
        self._entry_levels = None
