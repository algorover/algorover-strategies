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


def _hl2(bar: Bar) -> float:
    return (bar.high.as_double() + bar.low.as_double()) / 2.0


STRATEGY_SLUG = "wodi-ma-volatility-cross-flip"


class WodiMaVolatilityCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_length: PositiveInt = 16
    mid_length: PositiveInt = 48
    long_length: PositiveInt = 144
    bull_bear_length: PositiveInt = 432
    volatility_lookback: PositiveInt = 60
    volatility_threshold_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    close_fraction: PositiveFloat = 0.20
    enable_bull_bear: bool = False
    allow_long: bool = True
    allow_short: bool = True
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class WodiMaVolatilityCrossFlip(Strategy):
    """Multi-MA crossover with range volatility filter and percent stop.

    FMZ index 3849 (Multi-Moving-Average-Crossover-Trend-Following-Strategy-with-Volatility-Filter.md).
    Default Pine slots: short MA0(16), mid MA1(48), long MA2(144) on hl2 SMA; bull/bear MA3 disabled.
    Long when short>long and mid crosses above long with volatility filter and close>long MA; mirror for short.
    Partial-close branches run only when bull/bear filter enabled or one direction disabled; default exits via stop.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. ``notional_fraction`` replaces Pine equity percent sizing.

    Strategy Refactor V3: opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the source percent-of-equity
    ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A reversal closes
    reduce-only first and opens the new side in ``on_position_closed`` once the account is
    flat with nothing pending. The source ``stop_loss_pct`` stop (completed close versus the
    actual average entry) is kept; a breach, or a net position without a strategy position
    record after a restart, cancels open orders and latches reduce-only closes until flat
    with nothing pending. Partial closes use the actual position size, reduce-only.
    """

    def __init__(self, config: WodiMaVolatilityCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        if not 0.0 < config.close_fraction <= 1.0:
            raise ValueError("close_fraction must be in (0, 1]")
        if not (config.short_length < config.mid_length < config.long_length):
            raise ValueError("MA lengths must satisfy short < mid < long")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ma = SimpleMovingAverage(int(config.short_length))
        self._mid_ma = SimpleMovingAverage(int(config.mid_length))
        self._long_ma = SimpleMovingAverage(int(config.long_length))
        self._bull_bear_ma = SimpleMovingAverage(int(config.bull_bear_length))
        self._highs: deque[float] = deque(maxlen=int(config.volatility_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.volatility_lookback))
        self._prev_mid: float | None = None
        self._prev_long: float | None = None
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
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(close, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return
        partial = state.get("partial_close")
        if partial is not None:
            self._partial_close(partial)
            return
        side = None
        if state.get("long_sig") and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif state.get("short_sig") and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, trade: bool) -> dict | None:
        del trade
        prev_mid = self._prev_mid
        prev_long = self._prev_long
        hl2 = _hl2(bar)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._short_ma.update_raw(hl2)
        self._mid_ma.update_raw(hl2)
        self._long_ma.update_raw(hl2)
        self._bull_bear_ma.update_raw(hl2)
        if not (
            self._short_ma.initialized
            and self._mid_ma.initialized
            and self._long_ma.initialized
            and len(self._highs) >= int(self.config.volatility_lookback)
        ):
            return None
        short_val = float(self._short_ma.value)
        mid_val = float(self._mid_ma.value)
        long_val = float(self._long_ma.value)
        bull_bear_val = float(self._bull_bear_ma.value) if self._bull_bear_ma.initialized else long_val
        high_close = max(self._highs)
        low_close = min(self._lows)
        volatility = 100.0 * (high_close - low_close) / low_close if low_close else 0.0
        vol_ok = volatility > float(self.config.volatility_threshold_pct)
        long_condition = short_val > long_val and prev_mid is not None and prev_long is not None and prev_mid <= prev_long and mid_val > long_val
        short_condition = short_val < long_val and prev_mid is not None and prev_long is not None and prev_mid >= prev_long and mid_val < long_val
        self._prev_mid = mid_val
        self._prev_long = long_val
        bull_ok_long = not self.config.enable_bull_bear or close > bull_bear_val
        bull_ok_short = not self.config.enable_bull_bear or close < bull_bear_val
        long_sig = vol_ok and long_condition and close > long_val and bull_ok_long
        short_sig = vol_ok and short_condition and close < long_val and bull_ok_short
        partial_close: str | None = None
        if self.config.enable_bull_bear and self._bull_bear_ma.initialized:
            if close < bull_bear_val and self.portfolio.is_net_long(self.config.instrument_id):
                partial_close = "all_long"
            elif close > bull_bear_val and self.portfolio.is_net_short(self.config.instrument_id):
                partial_close = "all_short"
            elif close < bull_bear_val and short_val > long_val and long_condition and vol_ok and self.portfolio.is_net_short(self.config.instrument_id):
                partial_close = "partial_short"
            elif close > bull_bear_val and short_val < long_val and short_condition and vol_ok and self.portfolio.is_net_long(self.config.instrument_id):
                partial_close = "partial_long"
        elif not self.config.enable_bull_bear and not (self.config.allow_long and self.config.allow_short):
            if short_val > long_val and long_condition and vol_ok and self.portfolio.is_net_short(self.config.instrument_id):
                partial_close = "partial_short"
            elif short_val < long_val and short_condition and vol_ok and self.portfolio.is_net_long(self.config.instrument_id):
                partial_close = "partial_long"
        return {
            "long_sig": long_sig,
            "short_sig": short_sig,
            "partial_close": partial_close,
        }

    def _partial_close(self, kind: str) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self.instrument is None:
            return
        position = positions[0]
        if kind in {"all_long", "all_short"}:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        qty = position.quantity.as_double() * float(self.config.close_fraction)
        if qty <= 0:
            return
        try:
            reduce_qty = self.instrument.make_qty(qty, round_down=True)
        except ValueError:
            return
        if reduce_qty.as_double() <= 0:
            return
        side = OrderSide.SELL if position.is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=reduce_qty,
                reduce_only=True,
            ),
        )

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, close: float, *, is_long: bool) -> bool:
        """Source close-based percent stop from the actual average fill (restart-safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return close * 100.0 <= entry * (100.0 - pct)
        return close * 100.0 >= entry * (100.0 + pct)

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

        Returns True while the exit is still in progress; no entry on this path.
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
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self._short_ma.reset()
        self._mid_ma.reset()
        self._long_ma.reset()
        self._bull_bear_ma.reset()
        self._highs.clear()
        self._lows.clear()
        self._prev_mid = None
        self._prev_long = None
        self._exit_pending = False
        self._deferred_entry = None
