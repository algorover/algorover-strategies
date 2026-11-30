from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "five-day-ma-channel-mileage"


PositionSide = Literal[-1, 0, 1]
Ohlc = tuple[float, float, float, float]


def channel_averages(bars: list[Ohlc], length: int) -> tuple[float, float] | None:
    """Return the current high and low simple averages, or None while warming up."""
    if length <= 0:
        raise ValueError("length must be positive")
    if len(bars) < length:
        return None
    window = bars[-length:]
    return (
        sum(bar[1] for bar in window) / length,
        sum(bar[2] for bar in window) / length,
    )


def mileage_buy_signal(current: Ohlc, previous: list[Ohlc]) -> bool:
    """Return the exact four-candle mileage buy pattern from the source."""
    if len(previous) < 3:
        return False
    open_price, high, low, close = current
    body = close - open_price
    prior_bodies = [bar[3] - bar[0] for bar in previous[-3:]]
    return (
        close > open_price
        and high - close < body
        and open_price - low < body
        and all(body > prior_body for prior_body in prior_bodies)
        and open_price > previous[-1][3]
    )


def mileage_sell_signal(
    current: Ohlc,
    previous: list[Ohlc],
    average_high: float,
) -> bool:
    """Return the exact four-candle mileage sell pattern from the source."""
    if len(previous) < 3:
        return False
    open_price, _high, _low, close = current
    body = open_price - close
    prior_bodies = [bar[0] - bar[3] for bar in previous[-3:]]
    return (
        all(body > prior_body for prior_body in prior_bodies)
        and open_price > close
        and close > previous[-1][0]
        and close > average_high
    )


def source_signals(
    current: Ohlc,
    previous: list[Ohlc],
    average_high: float,
    average_low: float,
) -> tuple[bool, bool, bool, bool]:
    """Return long entry, short entry, long close, and short close signals."""
    close = current[3]
    buy_condition = close > average_high
    # The source's extra exit-trigger clause is always true when close is below average_low.
    sell_condition = close < average_low
    return (
        mileage_buy_signal(current, previous) and buy_condition,
        mileage_sell_signal(current, previous, average_high) and sell_condition,
        sell_condition,
        close > average_high,
    )


class FiveDayMaChannelMileageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 441097."""

    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0023
    warmup_days: PositiveInt = 14
    trade_start_ns: PositiveInt = 1


class FiveDayMaChannelMileageStrategy(Strategy):
    """Trade the source high-low average channel and mileage candle patterns.

    Managed runtime contract: one position sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (replacing the legacy fixed
    ``quantity``). An opposite entry closes the old side reduce-only first and
    opens only once flat with no working orders; openings are skipped while any
    order is open or in flight. The source exits only on the channel, so a
    ``stop_loss_pct`` stop from the actual average fill is checked on completed
    bars; it cancels orders and latches reduce-only closes until actually flat.
    The source short pattern needs ``close`` above the high average while its
    channel condition needs ``close`` below the low average, so shorts never open.
    """

    def __init__(self, config: FiveDayMaChannelMileageConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self._bars: deque[Ohlc] = deque(maxlen=max(config.channel_length, 4))
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False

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
        current = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        previous = list(self._bars)
        all_bars = previous + [current]
        averages = channel_averages(all_bars, self.config.channel_length)
        self._bars.append(current)
        if not allow_orders:
            return
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        current_side = self._current_side()
        loss_stop = current_side != 0 and self._loss_stop_hit(
            long=current_side == 1, high=current[1], low=current[2],
        )
        if self._exit_pending or loss_stop:
            self._run_exit_latch(current_side != 0)
            return
        if averages is None:
            return

        long_entry, short_entry, long_close, short_close = source_signals(
            current,
            previous,
            average_high=averages[0],
            average_low=averages[1],
        )
        close = current[3]
        if long_entry:
            self._submit_market_target(1, close)
        elif short_entry:
            self._submit_market_target(-1, close)
        elif current_side == 1 and long_close:
            # Pine closes each named entry only when its matching side is open.
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif current_side == -1 and short_close:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_market_target(self, target: PositionSide, price: float) -> None:
        """Open the source target without pyramiding; reverse close-first."""
        current_side = self._current_side()
        if target == 0 or target == current_side:
            return
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        if current_side != 0:
            self._reverse(side, price)
        elif not self._has_pending():
            self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    def _loss_stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill; fails closed without a fill price."""
        average = self._average_fill()
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

    def _run_exit_latch(self, has_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if has_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the current position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._pending_reversal = None
        self._exit_pending = False
