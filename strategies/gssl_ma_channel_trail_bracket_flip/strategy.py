from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _gssl_base(
    close: float,
    mah: float,
    mal: float,
    prev_bbb: int,
) -> tuple[int, float, float]:
    in_channel = close < mah and close > mal
    below_channel = close < mah and close < mal
    if in_channel:
        bbb = prev_bbb
    elif below_channel:
        bbb = -1
    else:
        bbb = 1
    if bbb == 1:
        return bbb, mal, mah
    return bbb, mah, mal


STRATEGY_SLUG = "gssl-ma-channel-trail-bracket-flip"


class GsslMaChannelTrailBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 0.43
    trail_activation_pct: PositiveFloat = 0.22
    trail_offset_pct: PositiveFloat = 0.0014
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class GsslMaChannelTrailBracketFlip(Strategy):
    """Generalized SSL channel crossover flip with fixed stop and trailing exit.

    FMZ index 5544 (Trend-Following-Channel-Breakout-Strategy-with-Moving-Average-and-Trailing-Stop.md).
    Executable Pine ``base()`` keeps channel stance inside the high/low SMA band; long on
    ``crossover(dn, up)``, short on ``crossover(up, dn)``; ``strategy.exit`` uses
    ``loss=fixedSL`` plus ``trail_points``/``trail_offset`` and opposite-cross flat.
    Pine ``fixedSL=300`` / ``fixedTP=150`` / ``trailTP=1`` price points → ``stop_loss_pct`` /
    ``trail_activation_pct`` / ``trail_offset_pct`` (points ÷ ~70k reference close). Source
    ``period: 3h`` → ``1-HOUR``; ``lb=10`` remapped to ``channel_length=30`` (3h→1h ratio).
    2026-08-21 review: pct defaults were ~7× too wide vs Pine point offsets on BTC scale.

    Port note: ``short_sig`` (``crossunder(up, dn)``) is the same condition as ``long_sig``
    (``crossover(dn, up)``), so the port trades long only; signal logic is kept unchanged.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite-signal close is reduce-only and the next entry
    is deferred until ``on_position_closed`` proves the account flat with no pending orders.
    Fixed stop and trailing exits latch (cancel open orders, keep closing reduce-only) until
    flat with nothing pending. After a restart with an open position and no stop state,
    the fixed stop is rebuilt from the actual ``avg_px_open``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    exit latch and restart stop rebuild.
    """

    def __init__(self, config: GsslMaChannelTrailBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        if config.trail_offset_pct >= 100:
            raise ValueError("trail_offset_pct must be below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma_high = SimpleMovingAverage(int(config.channel_length))
        self._sma_low = SimpleMovingAverage(int(config.channel_length))
        self._bbb = 0
        self._prev_up = 0.0
        self._prev_dn = 0.0
        self._entry_price = 0.0
        self._extreme_price = 0.0
        self._trail_stop_price = 0.0
        self._fixed_stop_price = 0.0
        self._trailing_active = False
        self._side: OrderSide | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        long_sig, short_sig = signals
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        if in_position and self._side is None and not self._restore_trade_state(is_long):
            # Open position without recoverable stop state: exit rather than hold unprotected.
            self._exit_pending = True
        protective_hit = in_position and self._side is not None and self._stop_or_trail_hit(high, low)
        if self._exit_pending or protective_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        target = OrderSide.BUY if long_sig else OrderSide.SELL if short_sig else None
        if (short_sig and is_long) or (long_sig and is_short):
            # Close the open side first; the next entry opens only once actually flat.
            self._deferred_entry = (target, close)
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_trade()
            return

        if target is None or self._has_pending():
            return
        if target == OrderSide.BUY and not is_long:
            self._enter(OrderSide.BUY, close)
        elif target == OrderSide.SELL and not is_short:
            self._enter(OrderSide.SELL, close)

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
        self._reset_trade()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _restore_trade_state(self, is_long: bool) -> bool:
        """Rebuild the fixed stop from the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._arm_trade(OrderSide.BUY if is_long else OrderSide.SELL, entry)
        return True

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_up = self._prev_up
        prev_dn = self._prev_dn
        self._sma_high.update_raw(high)
        self._sma_low.update_raw(low)
        if not self._sma_high.initialized or not self._sma_low.initialized:
            return None
        mah = float(self._sma_high.value)
        mal = float(self._sma_low.value)
        self._bbb, up, dn = _gssl_base(close, mah, mal, self._bbb or 0)
        long_sig = short_sig = False
        if trade:
            long_sig = _crossed_over(prev_dn, prev_up, dn, up)
            short_sig = _crossed_under(prev_up, prev_dn, up, dn)
        self._prev_up = up
        self._prev_dn = dn
        if not trade:
            return None
        return long_sig, short_sig

    def _stop_or_trail_hit(self, high: float, low: float) -> bool:
        if self._side is None:
            return False
        if self._side == OrderSide.BUY:
            if low * 100.0 <= self._entry_price * (100.0 - float(self.config.stop_loss_pct)):
                return True
            self._extreme_price = max(self._extreme_price, high)
            activation = float(self.config.trail_activation_pct) / 100.0
            offset = float(self.config.trail_offset_pct) / 100.0
            if not self._trailing_active and self._extreme_price >= self._entry_price * (1.0 + activation):
                self._trailing_active = True
            if self._trailing_active:
                candidate = self._extreme_price * (1.0 - offset)
                self._trail_stop_price = (
                    candidate if self._trail_stop_price <= 0.0 else max(self._trail_stop_price, candidate)
                )
                if low <= self._trail_stop_price:
                    return True
            return False
        if high * 100.0 >= self._entry_price * (100.0 + float(self.config.stop_loss_pct)):
            return True
        self._extreme_price = min(self._extreme_price, low)
        activation = float(self.config.trail_activation_pct) / 100.0
        offset = float(self.config.trail_offset_pct) / 100.0
        if not self._trailing_active and self._extreme_price <= self._entry_price * (1.0 - activation):
            self._trailing_active = True
        if self._trailing_active:
            candidate = self._extreme_price * (1.0 + offset)
            self._trail_stop_price = (
                candidate if self._trail_stop_price <= 0.0 else min(self._trail_stop_price, candidate)
            )
            if high >= self._trail_stop_price:
                return True
        return False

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
        self._arm_trade(side, price)

    def _arm_trade(self, side: OrderSide, price: float) -> None:
        self._side = side
        self._entry_price = price
        self._extreme_price = price
        self._trail_stop_price = 0.0
        self._trailing_active = False
        stop_frac = float(self.config.stop_loss_pct) / 100.0
        if side == OrderSide.BUY:
            self._fixed_stop_price = price * (1.0 - stop_frac)
        else:
            self._fixed_stop_price = price * (1.0 + stop_frac)

    def _reset_trade(self) -> None:
        self._side = None
        self._entry_price = 0.0
        self._extreme_price = 0.0
        self._trail_stop_price = 0.0
        self._fixed_stop_price = 0.0
        self._trailing_active = False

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

    def on_reset(self) -> None:
        self._sma_high.reset()
        self._sma_low.reset()
        self._bbb = 0
        self._prev_up = 0.0
        self._prev_dn = 0.0
        self._exit_pending = False
        self._deferred_entry = None
        self._reset_trade()
