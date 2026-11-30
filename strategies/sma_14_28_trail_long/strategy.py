from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-14-28-trail-long"


class Sma1428TrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 14
    slow_length: PositiveInt = 28
    stop_loss_pct: PositiveFloat = 2.0
    trail_trigger_pct: PositiveFloat = 1.2
    trail_offset_pct: PositiveFloat = 0.3
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.25
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.3


class Sma1428TrailLong(Strategy):
    """SMA(14)/SMA(28) sticky long-only stance with stop and trailing profit.

    FMZ index 3160 (Dual-Moving-Average-Reversal-Strategy.md). Executable Pine default
    is long-only: enter while ``sma14 >= sma28``, close when not; ``strategy.exit`` uses
    2% stop-loss and 1.2% trailing take-profit (25% of trigger band). Zignaly alert
    plumbing omitted. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces
    ``notional_fraction`` of the account balance; the average-fill stop floor and
    trailing stop are kept and latch reduce-only closes (no same-bar re-entry after a
    stop).
    """

    def __init__(self, config: Sma1428TrailLongConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.trail_offset_pct < 0.01 or config.trail_trigger_pct < 0.01:
            raise ValueError("trail_trigger_pct and trail_offset_pct must be >= 0.01")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._stop_price = 0.0
        self._entry_price = 0.0
        self._apex_high = 0.0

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_stance = self._advance(bar.close.as_double())
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending:
            self._latch_exit(side)
            return
        if side == 1:
            if not self._refresh_trail(high):
                # Restarted position without an average fill: no stop reference.
                self._latch_exit(side)
                return
            if low <= self._stop_price:
                self._latch_exit(side)
                return
        if long_stance is None or self._has_pending():
            return
        if side == 1 and not long_stance:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_stops()
            return
        if long_stance and side == 0 and self._submit_entry(close):
            self._apex_high = high
            self._entry_price = close
            self._stop_price = close * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            if self.portfolio.is_net_long(self.config.instrument_id):
                self._refresh_trail(high)

    def _advance(self, close: float) -> bool | None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not (self._fast.initialized and self._slow.initialized):
            return None
        return float(self._fast.value) >= float(self._slow.value)

    def _refresh_trail(self, high: float) -> bool:
        """Stop floor from the actual average fill plus the trailing profit stop."""
        entry = self._average_entry() or self._entry_price
        if entry <= 0.0:
            return False
        sl = float(self.config.stop_loss_pct) / 100.0
        trig = float(self.config.trail_trigger_pct) / 100.0
        trail = float(self.config.trail_offset_pct) / 100.0
        self._apex_high = max(self._apex_high, high)
        floor_stop = entry * (1.0 - sl)
        trail_stop = 0.0
        if self._apex_high >= entry * (1.0 + trig):
            trail_stop = self._apex_high * (1.0 - trail)
        prev = self._stop_price if self._stop_price > 0.0 else 0.0
        self._stop_price = max(floor_stop, trail_stop, prev)
        self._entry_price = entry
        return True

    def _reset_stops(self) -> None:
        self._stop_price = self._entry_price = self._apex_high = 0.0

    def on_position_closed(self, event) -> None:
        self._reset_stops()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _submit_entry(self, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                reduce_only=False,
            ),
        )
        return True

    def _quantity(self, price: float):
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._reset_stops()
        self._exit_pending = False
