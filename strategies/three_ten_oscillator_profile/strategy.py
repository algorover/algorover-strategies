from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "three-ten-oscillator-profile"
_STOP_ORDER_TYPES = (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)


def split_volume(volume: float, high: float, low: float, close: float) -> tuple[float, float] | None:
    """Return source-estimated buy/sell volume; zero-range bars map Pine ``na`` to None."""
    width = high - low
    if width < 0.0:
        raise ValueError("high must be greater than or equal to low")
    if width == 0.0:
        return None
    return volume * (close - low) / width, volume * (high - close) / width


@dataclass(frozen=True)
class OscillatorInputs:
    """Single-bar signal input; histories are oldest-first and exclude the current bar."""

    past_closes: tuple[float, ...]
    past_buy_volume: tuple[float, ...]
    past_sell_volume: tuple[float, ...]
    current_buy_volume: float
    current_sell_volume: float
    signal: float
    signal_slope: float
    macd: float
    macd_slope: float


def oscillator_direction(
    values: OscillatorInputs,
    *,
    lookback: int,
    signal_bias: float,
    macd_bias: float,
) -> str | None:
    """Reproduce both source if branches; later Long1 wins when both are true."""
    if lookback <= 0:
        raise ValueError("lookback must be positive")
    if len(values.past_closes) < lookback + 1:
        return None
    if len(values.past_buy_volume) < lookback or len(values.past_sell_volume) < lookback:
        return None
    closes = values.past_closes[-(lookback + 1) :]
    buys = values.past_buy_volume[-lookback:]
    sells = values.past_sell_volume[-lookback:]
    rising = sum(newer > older for older, newer in zip(closes, closes[1:]))
    falling = sum(newer < older for older, newer in zip(closes, closes[1:]))
    buyer_bias = sum(buy > sell for buy, sell in zip(buys, sells))
    volume_bias = sum(buys) > sum(sells)
    short_signal = (
        values.current_buy_volume > values.current_sell_volume * 1.5
        and rising == lookback
        and buyer_bias == lookback
        and values.macd > macd_bias
        and values.signal_slope < 0.0
        and values.macd_slope > 0.0
    )
    long_signal = (
        falling > 0
        and not volume_bias
        and values.signal_slope < 0.0
        and abs(values.signal) >= signal_bias
        and values.signal < 0.0
    )
    if long_signal:
        return "LONG"
    if short_signal:
        return "SHORT"
    return None


class ThreeTenOscillatorProfileConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 442016 six input parameters; the source's fixed quantity 10 maps to order_fraction."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bias: PositiveFloat = 0.26
    macd_bias: PositiveFloat = 0.8
    short_lookback: PositiveInt = 3
    long_lookback: PositiveInt = 10
    take_profit: PositiveFloat = 0.75
    stop_loss: PositiveFloat = 0.5
    warmup_days: PositiveInt = 40
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00090078
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class ThreeTenOscillatorProfile(Strategy):
    """Inversely named strategy using the 3/10 SMA spread, 16-period signal, and volume profile.

    Managed runtime contract: every opening bracket goes through the shared
    capital-fraction decision with the Runtime exposure snapshot (``_qty``). The legacy
    fixed quantity 10 maps to leverage 10 x order_fraction 0.00075065 (10 x 75.065 median
    SOLUSDT daily close, 2026-05-31..2026-08-29, over 100000 x 10). An opposite signal
    cancels the bracket and closes reduce-only first; the new bracket opens only in
    ``on_position_closed`` once flat with nothing pending. The reduce-only bracket
    stop-loss child is the loss exit; after a restart a position without a resting
    reduce-only stop gets its stop and target rebuilt from ``avg_px_open`` (or is closed
    via the exit latch when the stop is already breached or the record is missing).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    restart stop re-creation and exit latch.
    """

    def __init__(self, config: ThreeTenOscillatorProfileConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss < 0.01 or config.take_profit < 0.01:
            raise ValueError("stop_loss and take_profit must be at least 0.01 price units")
        self._exit_pending = False
        self._deferred_entry: tuple[str, float] | None = None
        self.instrument: Instrument | None = None
        # short_lookback and long_lookback are source inputs, but MACD remains fixed at 3/10.
        self.fast = SimpleMovingAverage(3)
        self.slow = SimpleMovingAverage(10)
        self.signal = SimpleMovingAverage(16)
        history = max(config.short_lookback + 2, 12)
        self.closes: deque[float] = deque(maxlen=history)
        self.buy_volumes: deque[float] = deque(maxlen=history)
        self.sell_volumes: deque[float] = deque(maxlen=history)
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        split = split_volume(
            bar.volume.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        direction: str | None = None
        if self.fast.initialized and self.slow.initialized:
            macd = self.fast.value - self.slow.value
            self.signal.update_raw(macd)
            if self.signal.initialized and self.previous_macd is not None and self.previous_signal is not None and split is not None:
                direction = oscillator_direction(
                    OscillatorInputs(
                        past_closes=tuple(self.closes),
                        past_buy_volume=tuple(self.buy_volumes),
                        past_sell_volume=tuple(self.sell_volumes),
                        current_buy_volume=split[0],
                        current_sell_volume=split[1],
                        signal=self.signal.value,
                        signal_slope=self.signal.value - self.previous_signal,
                        macd=macd,
                        macd_slope=macd - self.previous_macd,
                    ),
                    lookback=self.config.short_lookback,
                    signal_bias=float(self.config.signal_bias),
                    macd_bias=float(self.config.macd_bias),
                )
            self.previous_macd = macd
            if self.signal.initialized:
                self.previous_signal = self.signal.value
        self.closes.append(close)
        if split is not None:
            self.buy_volumes.append(split[0])
            self.sell_volumes.append(split[1])
        else:
            # Pine na makes window-dependent conditions false; clear windows across invalid bars.
            self.buy_volumes.clear()
            self.sell_volumes.clear()
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._restart_guard(close):
            return
        if direction is not None:
            self._apply_direction(direction, close)

    def _apply_direction(self, direction: str, close: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction == "LONG" and is_long) or (direction == "SHORT" and is_short):
            return
        if not is_long and not is_short and self._has_pending():
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (direction, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_bracket(direction, close)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, close = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_bracket(direction, close)

    def _restart_guard(self, close: float) -> bool:
        """Re-create a lost reduce-only stop after a restart; True while the exit latch runs.

        Orders pending acceptance count as present, so an in-flight stop is never duplicated.
        """
        instrument_id = self.config.instrument_id
        if self._exit_pending:
            return self._latch_exit()
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        open_orders = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        if not (is_long or is_short):
            # Flat: reduce-only legs left by a re-created stop/target are orphans.
            if open_orders and not inflight and all(o.is_reduce_only for o in open_orders):
                for order in open_orders:
                    self.cancel_order(order)
            return False
        if inflight or any(
            o.is_reduce_only and o.order_type in _STOP_ORDER_TYPES for o in open_orders
        ):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if len(positions) == 1 else 0.0
        if entry <= 0.0 or positions[0].is_long != is_long:
            return self._latch_exit()
        direction = 1.0 if is_long else -1.0
        stop = entry - direction * float(self.config.stop_loss)
        target = entry + direction * float(self.config.take_profit)
        if stop <= 0.0 or (close <= stop if is_long else close >= stop):
            return self._latch_exit()
        for order in open_orders:
            if order.is_reduce_only:
                self.cancel_order(order)
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY
        quantity = positions[0].quantity
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=instrument_id,
                order_side=exit_side,
                quantity=quantity,
                trigger_price=self.instrument.make_price(stop),
                reduce_only=True,
            ),
        )
        if target > 0.0:
            self.submit_order(
                self.order_factory.limit(
                    instrument_id=instrument_id,
                    order_side=exit_side,
                    quantity=quantity,
                    price=self.instrument.make_price(target),
                    reduce_only=True,
                ),
            )
        return False

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_bracket(self, direction: str, close: float) -> bool:
        """Submit a managed-size market entry with reduce-only OCO exits at source distances."""
        assert self.instrument is not None
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        take_profit = close + self.config.take_profit if side == OrderSide.BUY else close - self.config.take_profit
        stop_loss = close - self.config.stop_loss if side == OrderSide.BUY else close + self.config.stop_loss
        if take_profit <= 0.0 or stop_loss <= 0.0:
            return False
        try:
            tp_price = self.instrument.make_price(take_profit)
            sl_price = self.instrument.make_price(stop_loss)
        except ValueError:
            self.log.warning("Source absolute exit prices violate instrument precision")
            return False
        quantity = self._qty(close)
        if quantity is None:
            return False
        orders = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            entry_order_type=OrderType.MARKET,
            tp_order_type=OrderType.LIMIT,
            tp_price=tp_price,
            tp_post_only=False,
            sl_order_type=OrderType.STOP_MARKET,
            sl_trigger_price=sl_price,
        )
        return True

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.closes.clear()
        self.buy_volumes.clear()
        self.sell_volumes.clear()
        self.previous_macd = None
        self.previous_signal = None
        self._exit_pending = False
        self._deferred_entry = None
