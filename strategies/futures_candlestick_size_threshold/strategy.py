from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from datetime import timezone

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


STRATEGY_SLUG = "futures-candlestick-size-threshold"
SOURCE_START = datetime(2025, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=-6)))


class CandlestickSizeThresholdSignal:
    """Return the source candle direction at most once per exchange day."""

    def __init__(
        self,
        candle_size_threshold_ticks: float = 25.0,
        start_hour: int = 7,
        start_minute: int = 0,
        end_hour: int = 9,
        end_minute: int = 15,
    ) -> None:
        if candle_size_threshold_ticks <= 0:
            raise ValueError("candle_size_threshold_ticks must be positive")
        if not 0 <= start_hour <= 23 or not 0 <= end_hour <= 23:
            raise ValueError("hours must be between 0 and 23")
        if not 0 <= start_minute <= 59 or not 0 <= end_minute <= 59:
            raise ValueError("minutes must be between 0 and 59")
        self.candle_size_threshold_ticks = candle_size_threshold_ticks
        self.start_minutes = start_hour * 60 + start_minute
        self.end_minutes = end_hour * 60 + end_minute
        self._last_exchange_date = None
        self._has_traded_today = False

    def update(
        self,
        bar_time: datetime,
        open_price: float,
        high: float,
        low: float,
        close: float,
        tick_size: float,
    ) -> str | None:
        """Consume one completed bar and return LONG, SHORT, or no signal."""
        if bar_time.tzinfo is None:
            raise ValueError("bar_time must be timezone-aware")
        if tick_size <= 0:
            raise ValueError("tick_size must be positive")
        if high < low or not low <= open_price <= high or not low <= close <= high:
            raise ValueError("bar prices must remain within the high-low range")

        utc_time = bar_time.astimezone(timezone.utc)
        exchange_date = utc_time.date()
        if self._last_exchange_date != exchange_date:
            self._last_exchange_date = exchange_date
            self._has_traded_today = False

        fixed_cst_time = utc_time.astimezone(timezone(timedelta(hours=-6)))
        local_minutes = fixed_cst_time.hour * 60 + fixed_cst_time.minute
        threshold = self.candle_size_threshold_ticks * tick_size
        trigger = (
            utc_time >= SOURCE_START.astimezone(timezone.utc)
            and self.start_minutes <= local_minutes <= self.end_minutes
            and abs(high - low) >= threshold
            and not self._has_traded_today
        )
        if not trigger:
            return None

        # The source consumes the daily attempt before checking candle direction.
        self._has_traded_today = True
        if close > open_price:
            return "LONG"
        if close < open_price:
            return "SHORT"
        return None

    def reset(self) -> None:
        """Clear the daily signal state."""
        self._last_exchange_date = None
        self._has_traded_today = False


def close_anchored_exit_reason(
    side: str,
    bar_open: float,
    high: float,
    low: float,
    reference_close: float,
    stop_distance: float,
    take_profit_distance: float,
) -> str | None:
    """Return the first close-anchored exit touched by the current bar."""
    if side not in {"LONG", "SHORT"}:
        raise ValueError("side must be LONG or SHORT")
    if stop_distance <= 0 or take_profit_distance <= 0:
        raise ValueError("exit distances must be positive")
    if high < low or not low <= bar_open <= high:
        raise ValueError("bar prices must satisfy low <= open <= high")
    stop = reference_close - stop_distance if side == "LONG" else reference_close + stop_distance
    take_profit = (
        reference_close + take_profit_distance
        if side == "LONG"
        else reference_close - take_profit_distance
    )
    stop_touched = low <= stop if side == "LONG" else high >= stop
    take_touched = high >= take_profit if side == "LONG" else low <= take_profit
    if stop_touched and take_touched:
        high_first = abs(bar_open - high) < abs(bar_open - low)
        if side == "LONG":
            return "TAKE_PROFIT" if high_first else "STOP_LOSS"
        return "STOP_LOSS" if high_first else "TAKE_PROFIT"
    if stop_touched:
        return "STOP_LOSS"
    if take_touched:
        return "TAKE_PROFIT"
    return None


class FuturesCandlestickSizeThresholdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 483033 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    candle_size_threshold_ticks: PositiveFloat = 25.0
    take_profit_ticks: PositiveFloat = 50.0
    stop_loss_ticks: PositiveFloat = 40.0
    start_hour: int = 7
    start_minute: int = 0
    end_hour: int = 9
    end_minute: int = 15
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 7.5065e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 9e-05
    warmup_days: int = 0
    trade_start_ns: PositiveInt = 1


class FuturesCandlestickSizeThresholdStrategy(Strategy):
    """Trade large directional candles with the source dynamic bracket exits.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The legacy
    fixed 1.0 SOL ``quantity`` maps to ``order_fraction`` at the benchmark
    median price and 10x leverage. A reversal closes reduce-only first (instead
    of one double-size order) and opens the new side only once flat with no
    working orders. The source bracket re-anchors to every close, so a
    ``stop_loss_pct`` stop from the actual average fill is added; it cancels
    orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: FuturesCandlestickSizeThresholdConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_ticks < 0.01:
            raise ValueError("stop_loss_ticks must be >= 0.01")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        if config.warmup_days < 0:
            raise ValueError("warmup_days must not be negative")
        self.instrument: Instrument | None = None
        self.signal = CandlestickSizeThresholdSignal(
            candle_size_threshold_ticks=float(config.candle_size_threshold_ticks),
            start_hour=config.start_hour,
            start_minute=config.start_minute,
            end_hour=config.end_hour,
            end_minute=config.end_minute,
        )
        self._exit_reference_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        if self.config.warmup_days > 0:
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
        assert self.instrument is not None
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc)
        bar_open = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        tick_size = self.instrument.price_increment.as_double()
        position_side = self._position_side()
        exit_triggered = False
        if position_side is not None and self._exit_reference_close is not None:
            exit_triggered = close_anchored_exit_reason(
                position_side,
                bar_open,
                high,
                low,
                self._exit_reference_close,
                tick_size * float(self.config.stop_loss_ticks),
                tick_size * float(self.config.take_profit_ticks),
            ) is not None
        direction = self.signal.update(bar_time, bar_open, high, low, close, tick_size)
        if not allow_orders:
            self._exit_reference_close = close if position_side is not None else None
            return
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._pending_reversal = None
        is_long = position_side == "LONG"
        is_short = position_side == "SHORT"
        loss_stop = position_side is not None and self._loss_stop_hit(long=is_long, high=high, low=low)
        if self._exit_pending or loss_stop:
            self._run_exit_latch(is_long, is_short)
            self._exit_reference_close = None
            return
        if exit_triggered:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._exit_reference_close = None
            return
        if direction is not None and not self._has_pending() and direction != position_side:
            side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
            if position_side is not None:
                self._reverse(side, close)
            else:
                self._enter(side, close)
            self._exit_reference_close = close
            return
        self._exit_reference_close = close if position_side is not None else None

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    # ------------------------------------------------------------ risk exits

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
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


    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self.signal.reset()
        self._exit_reference_close = None
        self._pending_reversal = None
        self._exit_pending = False
