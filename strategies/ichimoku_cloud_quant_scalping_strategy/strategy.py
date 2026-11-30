from __future__ import annotations

from collections import deque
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-cloud-quant-scalping-strategy"


class _DonchianMid:
    """Track the midpoint of the highest high and lowest low."""

    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (max(self._highs) + min(self._lows)) / 2.0

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


class _PineV2Dmi:
    """Reproduce the recursive DMI and trailing SMA used by the Pine v2 source."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.smoothed_true_range = 0.0
        self.smoothed_plus = 0.0
        self.smoothed_minus = 0.0
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx: float | None = None
        self._dx_values: deque[float] = deque(maxlen=length)
        self._previous_high = 0.0
        self._previous_low = 0.0
        self._previous_close = 0.0

    def update(self, high: float, low: float, close: float) -> None:
        true_range = max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        upward = high - self._previous_high
        downward = self._previous_low - low
        plus_dm = max(upward, 0.0) if upward > downward else 0.0
        minus_dm = max(downward, 0.0) if downward > upward else 0.0

        self.smoothed_true_range += true_range - self.smoothed_true_range / self.length
        self.smoothed_plus += plus_dm - self.smoothed_plus / self.length
        self.smoothed_minus += minus_dm - self.smoothed_minus / self.length
        if self.smoothed_true_range == 0.0:
            self.plus_di = 0.0
            self.minus_di = 0.0
        else:
            self.plus_di = 100.0 * self.smoothed_plus / self.smoothed_true_range
            self.minus_di = 100.0 * self.smoothed_minus / self.smoothed_true_range

        denominator = self.plus_di + self.minus_di
        if denominator == 0.0:
            dx = 0.0
        else:
            dx = 100.0 * abs(self.plus_di - self.minus_di) / denominator
        self._dx_values.append(dx)
        if len(self._dx_values) == self.length:
            self.adx = sum(self._dx_values) / self.length

        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self.smoothed_true_range = 0.0
        self.smoothed_plus = 0.0
        self.smoothed_minus = 0.0
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx = None
        self._dx_values.clear()
        self._previous_high = 0.0
        self._previous_low = 0.0
        self._previous_close = 0.0


class IchimokuCloudQuantScalpingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_periods: PositiveInt = 7
    base_periods: PositiveInt = 26
    lagging_span2_periods: PositiveInt = 52
    displacement: PositiveInt = 26
    dmi_length: PositiveInt = 14
    threshold_input: PositiveFloat = 20.0
    use_trade_session: bool = True
    trade_session: str = "0400-1500"
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0007513
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009
    stop_loss_ticks: PositiveInt = 150
    take_profit_ticks: PositiveInt = 200
    warmup_days: PositiveInt = 2
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class IchimokuCloudQuantScalping(Strategy):
    """Port FMZ 436096 without substituting the article's ADX description.

    The Pine signal crosses the current seven-bar Donchian midpoint and checks
    +DI or -DI against a literal value of 20. The configurable threshold and
    the computed ADX are intentionally retained but do not affect entries.
    Protective prices use the instrument tick size, matching Pine profit/loss
    tick units.

    Managed runtime contract (V3): the legacy fixed ``trade_size`` of 1 unit is
    mapped to a capital fraction and every bracket entry is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. Entries are
    skipped while any order is open or in flight and the account is flat. The
    bracket stop is the loss exit; an open position without working orders (for
    example after a restart) gets a reduce-only stop rebuilt from the actual
    average fill, or is closed through a persistent reduce-only exit latch when
    that level was already breached on the completed bar.
    """

    _DIRECTIONAL_THRESHOLD = 20.0

    def __init__(self, config: IchimokuCloudQuantScalpingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_ticks < 1 or config.take_profit_ticks < 1:
            raise ValueError("stop_loss_ticks and take_profit_ticks must be >= 1")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._conversion = _DonchianMid(int(config.conversion_periods))
        self._base = _DonchianMid(int(config.base_periods))
        self._span_b = _DonchianMid(int(config.lagging_span2_periods))
        self._dmi = _PineV2Dmi(int(config.dmi_length))
        self._session_start, self._session_end = self._parse_session(config.trade_session)

    @staticmethod
    def _parse_session(session: str) -> tuple[int, int]:
        """Return inclusive start and exclusive end as UTC minutes of day."""
        parts = session.split("-")
        if len(parts) != 2 or any(len(part) != 4 or not part.isdigit() for part in parts):
            raise ValueError("trade_session must use HHMM-HHMM")

        def to_minute(value: str) -> int:
            hour = int(value[:2])
            minute = int(value[2:])
            if hour > 23 or minute > 59:
                raise ValueError("trade_session contains an invalid time")
            return hour * 60 + minute

        return to_minute(parts[0]), to_minute(parts[1])

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        conversion = self._advance(bar)
        if self._exit_pending:
            self._run_exit_latch()
            return
        if self._protect_orphan_position(bar):
            return
        if conversion is None or not self._is_trading_session(bar.ts_event) or self._has_pending():
            return

        close_price = bar.close.as_double()
        buy_signal, sell_signal = self._signals(bar, conversion)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if buy_signal and is_short:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif sell_signal and is_long:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif buy_signal and not is_long and not self._open_orders():
            self._submit_bracket(OrderSide.BUY, close_price)
        elif sell_signal and not is_short and not self._open_orders():
            self._submit_bracket(OrderSide.SELL, close_price)

    def _signals(self, bar: Bar, conversion: float) -> tuple[bool, bool]:
        open_price = bar.open.as_double()
        close_price = bar.close.as_double()
        buy_signal = (
            open_price < conversion
            and close_price > conversion
            and self._dmi.plus_di > self._DIRECTIONAL_THRESHOLD
        )
        sell_signal = (
            open_price > conversion
            and close_price < conversion
            and self._dmi.minus_di > self._DIRECTIONAL_THRESHOLD
        )
        return buy_signal, sell_signal

    def _advance(self, bar: Bar) -> float | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._conversion.update(high, low)
        self._base.update(high, low)
        self._span_b.update(high, low)
        self._dmi.update(high, low, close)
        return self._conversion.value

    def _is_trading_session(self, ts_event: int) -> bool:
        if not self.config.use_trade_session:
            return False
        minute = (ts_event // 60_000_000_000) % (24 * 60)
        if self._session_start <= self._session_end:
            return self._session_start <= minute < self._session_end
        return minute >= self._session_start or minute < self._session_end

    def _has_pending(self) -> bool:
        # Open bracket children are intentional and must not suppress later signals.
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
        )

    def _protective_prices(self, side: OrderSide, reference_price: float) -> tuple[float, float]:
        """Return take-profit and stop-loss prices in that order."""
        assert self.instrument is not None
        tick_size = self.instrument.price_increment.as_double()
        direction = 1.0 if side == OrderSide.BUY else -1.0
        take_profit = reference_price + direction * int(self.config.take_profit_ticks) * tick_size
        stop_loss = reference_price - direction * int(self.config.stop_loss_ticks) * tick_size
        return take_profit, stop_loss

    # ------------------------------------------------------------ V3 order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(
            self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        ) + list(self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id))

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ V3 risk exits

    def _protect_orphan_position(self, bar: Bar) -> bool:
        """Rebuild the bracket stop for a position without working orders.

        Returns True when the stop level was already breached on the completed
        bar and the exit latch took over.
        """
        positions = self._open_positions()
        if not positions or self._open_orders():
            return False
        position = positions[0]
        average = float(position.avg_px_open)
        if average <= 0.0 or not (position.is_long or position.is_short):
            self._run_exit_latch()
            return True
        distance = int(self.config.stop_loss_ticks) * self.instrument.price_increment.as_double()
        if position.is_long:
            level = average - distance
            breached = bar.low.as_double() <= level
            exit_side = OrderSide.SELL
        else:
            level = average + distance
            breached = bar.high.as_double() >= level
            exit_side = OrderSide.BUY
        if breached:
            self._run_exit_latch()
            return True
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=position.quantity,
                trigger_price=self.instrument.make_price(level),
                reduce_only=True,
            ),
        )
        return False

    def _run_exit_latch(self) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    # ------------------------------------------------------------ V3 openings

    def _submit_bracket(self, side: OrderSide, reference_price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(reference_price)
        if quantity is None:
            return
        take_profit, stop_loss = self._protective_prices(side, reference_price)
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=self.instrument.make_price(take_profit),
            tp_post_only=False,
            sl_trigger_price=self.instrument.make_price(stop_loss),
        )

    def _qty(self, price: float) -> Quantity | None:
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._conversion.reset()
        self._base.reset()
        self._span_b.reset()
        self._dmi.reset()
        self._exit_pending = False
