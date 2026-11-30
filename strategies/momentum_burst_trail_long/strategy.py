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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-burst-trail-long"


class MomentumBurstTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trail_pct: PositiveFloat = 3.0
    breakout_pct: PositiveFloat = 3.8
    max_breakout_pct: PositiveFloat = 10.0
    close_to_high_ratio: PositiveFloat = 70.0
    sma_trend_length: PositiveInt = 200
    require_avg_volume: bool = False
    volume_sma_length: PositiveInt = 50
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.24


class MomentumBurstTrailLong(Strategy):
    """Long-only momentum burst with percent trailing stop.

    FMZ index 3091 (The-Momentum-Burst-Tracking-Strategy.md). Entry when daily
    return, close-in-range strength, rising volume, and price above SMA(200) align.
    Trailing stop ratchets at ``close * (1 - trailPct/100)``; exit when ``low`` hits
    trail. Pine stop-entry at signal-bar ``high`` approximated with bar-close market
    fill (``process_orders_on_close``). ``IncludeAvgVolume`` default false omitted.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Long-only per Pine entries.

    Strategy Refactor V3: the source account-balance sizing is replaced by the
    shared managed capital-fraction decision with the Runtime exposure snapshot
    (legacy ``notional_fraction`` 0.2 maps to ``order_fraction`` 0.2 at venue
    leverage 1). The source trailing stop is the loss exit; a trail hit cancels
    open orders and closes reduce-only through a latch that repeats until flat
    with nothing pending (no same-bar re-entry on that path). A long without a
    trail (for example after a restart) rebuilds it from the actual average entry
    price, or is closed when no strategy position record exists.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, trail rebuild and
    exit latch; ``notional_fraction`` removed.
    """

    def __init__(self, config: MomentumBurstTrailLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.trail_pct < 100:
            raise ValueError("trail_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma_trend = SimpleMovingAverage(int(config.sma_trend_length))
        self._volume_sma = SimpleMovingAverage(int(config.volume_sma_length))
        self._volumes: deque[float] = deque(maxlen=int(config.volume_sma_length) + 2)
        self._prev_close: float | None = None
        self._prev_volume: float | None = None
        self._trail_price: float | None = None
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
        if self._exit_pending and self._latch_exit(
            self.portfolio.is_net_long(self.config.instrument_id),
        ):
            self._advance(bar, trade=False)
            return
        if self._has_pending():
            return

        long_sig = self._advance(bar, trade=True)
        self._trade(bar, long_sig)

    def _trade(self, bar: Bar, long_sig: bool) -> None:
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        percent_mult = (100.0 - float(self.config.trail_pct)) / 100.0

        if is_long and self._trail_price is None:
            self._trail_price = self._rebuild_trail(percent_mult)
            if self._trail_price is None:
                # No strategy position record: exit, never hold unprotected.
                self._latch_exit(True)
                return
        if is_long and self._trail_price is not None:
            self._trail_price = max(close * percent_mult, self._trail_price)
            if low <= self._trail_price:
                self._trail_price = None
                self._latch_exit(True)
                return

        if not is_long and long_sig:
            self._enter(OrderSide.BUY, close)
            self._trail_price = close * percent_mult

    def _rebuild_trail(self, percent_mult: float) -> float | None:
        """Rebuild a missing trail from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry * percent_mult if entry > 0.0 else None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        close = bar.close.as_double()
        volume = float(bar.volume)
        prev_close = self._prev_close
        prev_volume = self._prev_volume

        self._sma_trend.update_raw(close)
        self._volumes.append(volume)
        self._volume_sma.update_raw(volume)

        long_sig = False
        if (
            trade
            and prev_close is not None
            and prev_volume is not None
            and self._sma_trend.initialized
            and prev_close > 0.0
        ):
            pct_change = ((close - prev_close) / prev_close) * 100.0
            range_top = high - open_px
            close_strength = ((close - open_px) / range_top * 100.0) if range_top > 0.0 else 0.0
            volume_ok = volume > prev_volume
            if self.config.require_avg_volume and self._volume_sma.initialized:
                volume_ok = volume_ok and volume >= float(self._volume_sma.value)
            trend_val = float(self._sma_trend.value)
            long_cond = (
                volume_ok
                and pct_change > float(self.config.breakout_pct)
                and close_strength > float(self.config.close_to_high_ratio)
                and pct_change < float(self.config.max_breakout_pct)
            )
            long_sig = long_cond and close > trend_val and open_px > trend_val

        self._prev_close = close
        self._prev_volume = volume
        return long_sig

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

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._volumes.clear()
        self._prev_close = None
        self._prev_volume = None
        self._trail_price = None
        self._exit_pending = False
