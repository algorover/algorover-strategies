from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _DonchianMid:
    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (min(self._lows) + max(self._highs)) / 2.0

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


STRATEGY_SLUG = "ichimoku-tk-cross-cloud-bracket"


class IchimokuTkCrossCloudBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    senkou_b_period: PositiveInt = 52
    stop_loss_pct: PositiveFloat = 0.5
    take_profit_pct: PositiveFloat = 1.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class IchimokuTkCrossCloudBracket(Strategy):
    """Tenkan/Kijun cross with undelayed cloud filter and percent brackets.

    FMZ index 2968 — Ichimoku-Scalping-Strategy-for-5-Minute-Timeframe.md.
    Pine enters on ``crossover/crossunder(conversion, base)`` when close is
    above/below both leading spans (no displacement on cloud check). Brackets
    use ``position_avg_price`` percent stop/take-profit. Article 5-minute
    timeframe mapped to 1-hour bars.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Brackets are rebuilt every bar from the actual average entry
    price (``avg_px_open``) and checked on bar closes, so they survive a restart. A stop
    breach, or a net position without a strategy position record, cancels open orders and
    latches reduce-only closes until actually flat with nothing pending. A reversal (or a
    signal on a take-profit bar) closes first and opens only after ``on_position_closed``
    proves the account flat with no pending orders.

    Changelog:
    - 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill brackets, close-then-open
      flip and exit latch.
    - 2026-08-12: Opposite TK cross alone no longer flats; reverse only on full
      cloud-filtered signal (Pine ``strategy.entry``), else hold for brackets.
    """

    def __init__(self, config: IchimokuTkCrossCloudBracketConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._conversion = _DonchianMid(int(config.conversion_period))
        self._base = _DonchianMid(int(config.base_period))
        self._senkou_b = _DonchianMid(int(config.senkou_b_period))
        self._prev_tenkan: float | None = None
        self._prev_kijun: float | None = None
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

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        cross = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(close, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if cross is None or self._has_pending():
            return
        close, tk_up, tk_down, span_a, span_b = cross
        long_sig = tk_up and close > span_a and close > span_b
        short_sig = tk_down and close < span_a and close < span_b
        closing = False
        if (is_long or is_short) and self._take_profit_hit(close, is_long=is_long):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = is_short = False
            closing = True
        side: OrderSide | None = None
        if long_sig and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif short_sig and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if closing or is_long or is_short:
            # Close first; open the new side only once actually flat with nothing pending.
            if not closing:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._deferred_entry = (side, close)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar) -> tuple[float, bool, bool, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_tenkan, prev_kijun = self._prev_tenkan, self._prev_kijun
        self._conversion.update(high, low)
        self._base.update(high, low)
        self._senkou_b.update(high, low)
        if (
            prev_tenkan is None
            or prev_kijun is None
            or not self._conversion.initialized
            or not self._base.initialized
            or not self._senkou_b.initialized
        ):
            self._prev_tenkan = self._conversion.value
            self._prev_kijun = self._base.value
            return None
        tenkan = self._conversion.value
        kijun = self._base.value
        senkou_b = self._senkou_b.value
        assert tenkan is not None and kijun is not None and senkou_b is not None
        span_a = (tenkan + kijun) / 2.0
        span_b = senkou_b
        tk_up = prev_tenkan <= prev_kijun and tenkan > kijun
        tk_down = prev_tenkan >= prev_kijun and tenkan < kijun
        self._prev_tenkan = tenkan
        self._prev_kijun = kijun
        return close, tk_up, tk_down, span_a, span_b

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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, close: float, *, is_long: bool) -> bool:
        entry = self._average_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return close * 100.0 <= entry * (100.0 - pct)
        return close * 100.0 >= entry * (100.0 + pct)

    def _take_profit_hit(self, close: float, *, is_long: bool) -> bool:
        entry = self._average_entry()
        if entry is None:
            return False
        pct = float(self.config.take_profit_pct)
        if is_long:
            return close * 100.0 >= entry * (100.0 + pct)
        return close * 100.0 <= entry * (100.0 - pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._conversion.reset()
        self._base.reset()
        self._senkou_b.reset()
        self._prev_tenkan = self._prev_kijun = None
        self._exit_pending = False
        self._deferred_entry = None
