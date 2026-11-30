from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-ema-cascade-bracket-flip"


class SmaEmaCascadeBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_length: PositiveInt = 5
    mid_sma_length: PositiveInt = 13
    slow_sma_length: PositiveInt = 21
    fast_ema_length: PositiveInt = 75
    mid_ema_length: PositiveInt = 90
    slow_ema_length: PositiveInt = 200
    take_profit_pct: PositiveFloat = 0.004
    stop_loss_pct: PositiveFloat = 0.002
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaEmaCascadeBracketFlip(Strategy):
    """SMA/EMA cascade stack entries with percent bracket exits.

    FMZ index 4109 (多时间轴均线策略Multi-Timeframe-Moving-Average-Strategy.md).
    Long when SMA5>SMA13>SMA21 and short SMA stack above EMA75>EMA90>EMA200; short
    symmetric below. Pine ``strategy.exit`` profit=200 / loss=100 quote units →
    ``take_profit_pct`` / ``stop_loss_pct``. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The source
    fraction brackets (frozen from the signal close, set only after an entry is
    submitted) remain the loss exit; a hit cancels orders and latches reduce-only closes
    until flat with nothing pending. A position without bracket state (for example after
    a restart) rebuilds the brackets from the actual average fill (``avg_px_open``).
    """

    def __init__(self, config: SmaEmaCascadeBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be in [0.0001, 1)")
        if not config.take_profit_pct >= 0.0001:
            raise ValueError("take_profit_pct must be >= 0.0001")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._sma_fast = SimpleMovingAverage(int(config.fast_sma_length))
        self._sma_mid = SimpleMovingAverage(int(config.mid_sma_length))
        self._sma_slow = SimpleMovingAverage(int(config.slow_sma_length))
        self._ema_fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._ema_mid = ExponentialMovingAverage(int(config.mid_ema_length))
        self._ema_slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_price = 0.0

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

        high = bar.high.as_double()
        low = bar.low.as_double()
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source fraction brackets; rebuilt from the actual fill when state is missing."""
        if self._entry_price <= 0.0:
            entry = self._avg_entry()
            if entry is None:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            if is_long:
                self._set_bracket_long(entry)
            else:
                self._set_bracket_short(entry)
        if is_long:
            return self._bracket_hit_long(high, low)
        return self._bracket_hit_short(high, low)

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _bracket_hit_long(self, high: float, low: float) -> bool:
        if self._entry_price <= 0.0:
            return False
        if high >= self._take_profit_price:
            return True
        return low <= self._stop_price

    def _bracket_hit_short(self, high: float, low: float) -> bool:
        if self._entry_price <= 0.0:
            return False
        if low <= self._take_profit_price:
            return True
        return high >= self._stop_price

    def _set_bracket_long(self, entry: float) -> None:
        self._entry_price = entry
        tp = float(self.config.take_profit_pct)
        sl = float(self.config.stop_loss_pct)
        self._take_profit_price = entry * (1.0 + tp)
        self._stop_price = entry * (1.0 - sl)

    def _set_bracket_short(self, entry: float) -> None:
        self._entry_price = entry
        tp = float(self.config.take_profit_pct)
        sl = float(self.config.stop_loss_pct)
        self._take_profit_price = entry * (1.0 - tp)
        self._stop_price = entry * (1.0 + sl)

    def _clear_bracket(self) -> None:
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_price = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._sma_fast.update_raw(close)
        self._sma_mid.update_raw(close)
        self._sma_slow.update_raw(close)
        self._ema_fast.update_raw(close)
        self._ema_mid.update_raw(close)
        self._ema_slow.update_raw(close)
        if not all(
            x.initialized
            for x in (
                self._sma_fast,
                self._sma_mid,
                self._sma_slow,
                self._ema_fast,
                self._ema_mid,
                self._ema_slow,
            )
        ):
            return None

        sma_f = float(self._sma_fast.value)
        sma_m = float(self._sma_mid.value)
        sma_s = float(self._sma_slow.value)
        ema_f = float(self._ema_fast.value)
        ema_m = float(self._ema_mid.value)
        ema_s = float(self._ema_slow.value)

        long_cond = (
            sma_f > sma_m > sma_s > ema_f > ema_m > ema_s
        )
        short_cond = (
            sma_f < sma_m < sma_s < ema_f < ema_m < ema_s
        )
        if not trade:
            return None
        return {"long": long_cond, "short": short_cond}

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_bracket()
        if self._deferred_entry is None:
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )
        if side == OrderSide.BUY:
            self._set_bracket_long(price)
        else:
            self._set_bracket_short(price)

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
        self._sma_fast.reset()
        self._sma_mid.reset()
        self._sma_slow.reset()
        self._ema_fast.reset()
        self._ema_mid.reset()
        self._ema_slow.reset()
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
