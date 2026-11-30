from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _stop_hit(
    avg_entry_price: float | None,
    *,
    long: bool,
    low: float,
    high: float,
    stop_loss_pct: float,
) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not missed by float rounding.
    """
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    if long:
        return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


STRATEGY_SLUG = "dual-ema-sr-hl-cross"


class DualEmaSrHlCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_slow_length: PositiveInt = 34
    ema_fast_length: PositiveInt = 13
    hl_window: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualEmaSrHlCross(Strategy):
    """A2MK dual-EMA with highest/lowest EMA bounds and inverted cross entries.

    FMZ index 3129 (基于双EMA的趋势追踪策略Trend-Following-Strategy-Based-on-Dual-EMA.md).
    Pine builds ``ema_sr`` from HL mid with prior close, smooths rolling high/low of
    ``ema_sr``, selects ``ema_ysl``, then ``crossover(ema_ysl, ema_sr)`` opens short and
    ``crossunder`` opens long (Pine entry ids are swapped). Bar TF: source ``period: 1h``
    → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The
    source has no loss exit, so a ``stop_loss_pct`` stop from the actual
    average fill, checked on completed bars, latches reduce-only closes until
    actually flat with no working orders. A reversal closes reduce-only first
    and opens only once flat with no working orders.
    """

    def __init__(self, config: DualEmaSrHlCrossConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_sr = ExponentialMovingAverage(int(config.ema_slow_length))
        self._highest_ema = ExponentialMovingAverage(int(config.ema_fast_length))
        self._lowest_ema = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_sr_history: deque[float] = deque(maxlen=int(config.hl_window))
        self._prev_close: float | None = None
        self._prev_ema_ysl: float | None = None
        self._prev_ema_sr: float | None = None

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
        state = self._advance(bar)
        # A reversal that could not open before this bar is stale; the new bar decides.
        self._pending_entry = None
        if self._exit_pending or self._stop_required(bar):
            self._exit_pending = True
            self._run_exit_latch()
            return
        if state is None or self._has_pending():
            return

        long_sig, short_sig = state
        if not long_sig and not short_sig:
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if long_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _stop_required(self, bar: Bar) -> bool:
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        if not (is_long or self.portfolio.is_net_short(instrument_id)):
            return False
        positions = self._open_positions()
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(
            avg,
            long=is_long,
            low=bar.low.as_double(),
            high=bar.high.as_double(),
            stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        if self._prev_close is None:
            self._prev_close = bar.close.as_double()
            return None

        high = bar.high.as_double()
        low = bar.low.as_double()
        hl_mid = (max(self._prev_close, high) + min(self._prev_close, low)) / 2.0
        self._prev_close = bar.close.as_double()

        self._ema_sr.update_raw(hl_mid)
        if not self._ema_sr.initialized:
            return None

        ema_sr_val = float(self._ema_sr.value)
        self._ema_sr_history.append(ema_sr_val)
        if len(self._ema_sr_history) < int(self.config.hl_window):
            return None

        roll_high = max(self._ema_sr_history)
        roll_low = min(self._ema_sr_history)
        self._highest_ema.update_raw(roll_high)
        self._lowest_ema.update_raw(roll_low)
        if not self._highest_ema.initialized or not self._lowest_ema.initialized:
            return None

        highest_val = float(self._highest_ema.value)
        lowest_val = float(self._lowest_ema.value)
        ema_ysl = lowest_val if ema_sr_val > highest_val else highest_val

        long_sig = short_sig = False
        if self._prev_ema_ysl is not None and self._prev_ema_sr is not None:
            if _crossed_under(self._prev_ema_ysl, self._prev_ema_sr, ema_ysl, ema_sr_val):
                long_sig = True
            elif _crossed_over(self._prev_ema_ysl, self._prev_ema_sr, ema_ysl, ema_sr_val):
                short_sig = True

        self._prev_ema_ysl = ema_ysl
        self._prev_ema_sr = ema_sr_val
        return long_sig, short_sig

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

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        assert self.instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self._pending_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_entry = None
        side, price = pending
        self._enter(side, price)

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_sr.reset()
        self._highest_ema.reset()
        self._lowest_ema.reset()
        self._ema_sr_history.clear()
        self._prev_close = None
        self._prev_ema_ysl = None
        self._prev_ema_sr = None
        self._exit_pending = False
        self._pending_entry = None
