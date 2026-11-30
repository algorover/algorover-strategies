from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ma-ribbon-spread-trail-flip"


class _WeightedMovingAverage:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._values: list[float] = []
        self._weight_sum = period * (period + 1) / 2

    def update(self, price: float) -> None:
        self._values.append(price)
        if len(self._values) > self.period:
            self._values.pop(0)
        if len(self._values) == self.period:
            self.value = sum(
                weight * item for weight, item in enumerate(self._values, start=1)
            ) / self._weight_sum

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self.value = None
        self._values.clear()


class MaRibbonSpreadTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_lower_length: PositiveInt = 5
    fast_upper_length: PositiveInt = 25
    slow_lower_length: PositiveInt = 28
    slow_upper_length: PositiveInt = 72
    spread_bars_required: PositiveInt = 2
    trailing_stop_pct: PositiveFloat = 0.03
    take_profit_pct: PositiveFloat = 0.03
    trailing_profit_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaRibbonSpreadTrailFlip(Strategy):
    """Dual MA-ribbon spread momentum with trail and take-profit exits.

    FMZ index 4172 (多重MA带动量交易策略Multi-Timeframe-Moving-Average-Momentum-Trading-Strategy.md).
    Fast ribbon average of EMA(5) and WMA(25); slow ribbon EMA(28)+WMA(72). Entry when all three
    ribbon spreads widen for two consecutive bars (``xup/sup/fup>=2`` or bear mirror). Exit via
    3% trailing stop and 3% take-profit with 1% trail pullback (Pine defaults ``isTS=true``,
    ``fastExit=false`` disable ribbon-cross ``long_sos``). Decorative RSI/KC blocks and date
    window omitted. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-18: trade-state transitions only on live bars; ribbon SOS exit omitted.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An entry against an actual open position
    closes it reduce-only first and opens only in ``on_position_closed`` once flat with
    nothing pending. Trail and take-profit exits latch until flat with nothing pending.
    A position without trail state after a restart, or a net position without a strategy
    position record, is closed. The signal state machine is unchanged.
    """

    def __init__(self, config: MaRibbonSpreadTrailFlipConfig) -> None:
        super().__init__(config)
        if config.trailing_profit_pct > config.take_profit_pct:
            raise ValueError("trailing_profit_pct cannot exceed take_profit_pct")
        if config.trailing_stop_pct < 0.001:
            raise ValueError("trailing_stop_pct must be at least 0.001")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_lower = ExponentialMovingAverage(int(config.fast_lower_length))
        self._fast_upper = _WeightedMovingAverage(int(config.fast_upper_length))
        self._slow_lower = ExponentialMovingAverage(int(config.slow_lower_length))
        self._slow_upper = _WeightedMovingAverage(int(config.slow_upper_length))
        self._xup = self._xdn = self._fup = self._fdn = self._sup = self._sdn = 0
        self._prev_fast_avg: float | None = None
        self._prev_slow_avg: float | None = None
        self._prev_spread_main: float | None = None
        self._prev_spread_fast: float | None = None
        self._prev_spread_slow: float | None = None
        self._trade_state = 0
        self._entry_price = 0.0
        self._last_high = 0.0
        self._last_low = 0.0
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        net_long = self.portfolio.is_net_long(self.config.instrument_id)
        net_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = net_long or net_short
        unprotected = in_position and self._unprotected_position()
        if unprotected:
            self._reset_trade()
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            net_long = net_short = False
        if signals is None or self._has_pending():
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_px = bar.open.as_double()
        is_long = self._trade_state == 1
        is_short = self._trade_state == -1

        long_close = short_close = False
        if is_long:
            long_close = self._long_exit_hit(high, low, open_px, signals)
        if is_short:
            short_close = self._short_exit_hit(high, low, open_px, signals)

        if (long_close and not signals["long_entry"]) or (
            short_close and not signals["short_entry"]
        ):
            self._reset_trade()
            self._latch_exit(in_position)
            return

        if signals["long_entry"] and not is_long:
            if net_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
            self._trade_state = 1
            self._entry_price = close
            self._last_high = high
            self._last_low = low
        elif signals["short_entry"] and not is_short:
            if net_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)
            self._trade_state = -1
            self._entry_price = close
            self._last_high = high
            self._last_low = low
        elif is_long:
            self._last_high = max(self._last_high, high)
        elif is_short:
            self._last_low = min(self._last_low, low) if self._last_low > 0 else low

    def _unprotected_position(self) -> bool:
        """Return True for an actual position without a record or without trail state."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return not positions or self._entry_price <= 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._fast_lower.update_raw(close)
        self._fast_upper.update(close)
        self._slow_lower.update_raw(close)
        self._slow_upper.update(close)
        if not all(
            x.initialized
            for x in (self._fast_lower, self._slow_lower)
        ) or self._fast_upper.value is None or self._slow_upper.value is None:
            return None

        fast_lower = float(self._fast_lower.value)
        fast_upper = float(self._fast_upper.value)
        slow_lower = float(self._slow_lower.value)
        slow_upper = float(self._slow_upper.value)
        ema_fast = (fast_lower + fast_upper) / 2.0
        ema_slow = (slow_lower + slow_upper) / 2.0
        prev_fast = self._prev_fast_avg
        prev_slow = self._prev_slow_avg

        spread_main = ema_fast - ema_slow
        spread_fast = fast_lower - fast_upper
        spread_slow = slow_lower - slow_upper
        prev_spread_main = self._prev_spread_main
        prev_spread_fast = self._prev_spread_fast
        prev_spread_slow = self._prev_spread_slow

        req = int(self.config.spread_bars_required)
        if spread_main > 0 and prev_spread_main is not None and spread_main > prev_spread_main:
            self._xup += 1
        else:
            self._xup = 0
        if spread_main < 0 and prev_spread_main is not None and spread_main < prev_spread_main:
            self._xdn += 1
        else:
            self._xdn = 0
        if spread_fast > 0 and prev_spread_fast is not None and spread_fast > prev_spread_fast:
            self._fup += 1
        else:
            self._fup = 0
        if spread_fast < 0 and prev_spread_fast is not None and spread_fast < prev_spread_fast:
            self._fdn += 1
        else:
            self._fdn = 0
        if spread_slow > 0 and prev_spread_slow is not None and spread_slow > prev_spread_slow:
            self._sup += 1
        else:
            self._sup = 0
        if spread_slow < 0 and prev_spread_slow is not None and spread_slow < prev_spread_slow:
            self._sdn += 1
        else:
            self._sdn = 0

        buy = self._xup >= req and self._sup >= req and self._fup >= req
        sell = self._xdn >= req and self._sdn >= req and self._fdn >= req
        prev_state = self._trade_state
        long_entry = short_entry = False
        if trade:
            if self._trade_state == 0:
                if buy:
                    self._trade_state = 1
                elif sell:
                    self._trade_state = -1
            long_entry = self._trade_state == 1 and prev_state != 1
            short_entry = self._trade_state == -1 and prev_state != -1

        self._prev_fast_avg = ema_fast
        self._prev_slow_avg = ema_slow
        self._prev_spread_main = spread_main
        self._prev_spread_fast = spread_fast
        self._prev_spread_slow = spread_slow
        if not trade:
            return None
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
        }

    def _long_exit_hit(self, high: float, low: float, open_px: float, signals: dict) -> bool:
        ts = float(self.config.trailing_stop_pct)
        tp = float(self.config.take_profit_pct)
        ttp = float(self.config.trailing_profit_pct)
        entry = self._entry_price
        if entry <= 0:
            return False
        if low <= self._last_high * (1.0 - ts):
            return True
        if self._last_high >= entry * (1.0 + tp) and low <= self._last_high * (1.0 - ttp):
            return True
        return False

    def _short_exit_hit(self, high: float, low: float, open_px: float, signals: dict) -> bool:
        ts = float(self.config.trailing_stop_pct)
        tp = float(self.config.take_profit_pct)
        ttp = float(self.config.trailing_profit_pct)
        entry = self._entry_price
        if entry <= 0:
            return False
        if high >= self._last_low * (1.0 + ts):
            return True
        if self._last_low <= entry * (1.0 - tp) and high >= self._last_low * (1.0 + ttp):
            return True
        return False

    def _reset_trade(self) -> None:
        self._trade_state = 0
        self._entry_price = 0.0
        self._last_high = 0.0
        self._last_low = 0.0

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

    def on_reset(self) -> None:
        self._fast_lower.reset()
        self._fast_upper.reset()
        self._slow_lower.reset()
        self._slow_upper.reset()
        self._xup = self._xdn = self._fup = self._fdn = self._sup = self._sdn = 0
        self._prev_fast_avg = None
        self._prev_slow_avg = None
        self._prev_spread_main = None
        self._prev_spread_fast = None
        self._prev_spread_slow = None
        self._reset_trade()
        self._exit_pending = False
        self._deferred_entry = None
