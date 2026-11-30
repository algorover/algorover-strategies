from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


UTC = timezone.utc
STRATEGY_SLUG = "two-hundred-ema-vwap-mfi"


def money_flow_index(
    sources: list[float],
    volumes: list[float],
    length: int,
) -> float | None:
    """Return the latest-window MFI using Pine `ta.mfi(source, length)`, or None if unready."""
    if length <= 0:
        raise ValueError("length must be a positive integer")
    if len(sources) != len(volumes):
        raise ValueError("price and volume sequence lengths must match")
    if len(sources) < length + 1:
        return None
    positive = 0.0
    negative = 0.0
    for index in range(len(sources) - length, len(sources)):
        flow = sources[index] * volumes[index]
        if sources[index] > sources[index - 1]:
            positive += flow
        elif sources[index] < sources[index - 1]:
            negative += flow
    if negative == 0.0:
        return 100.0 if positive > 0.0 else 50.0
    return 100.0 - 100.0 / (1.0 + positive / negative)


def trend_signal(
    *,
    close: float,
    prior_closes: list[float],
    ema: float,
    vwap: float,
    mfi: float,
    higher_ema: float,
    buffer_pct: float,
    mfi_buy_threshold: float,
    mfi_sell_threshold: float,
    consecutive_closes: int,
) -> int:
    """Reproduce the source conditions, returning 1 long, -1 short, or 0 no signal."""
    if consecutive_closes <= 0:
        raise ValueError("consecutive_closes must be a positive integer")
    if len(prior_closes) < consecutive_closes:
        return 0
    recent = prior_closes[-consecutive_closes:]
    rising = all(close > value for value in recent)
    falling = all(close < value for value in recent)
    ratio = buffer_pct / 100.0
    if (
        close > ema * (1.0 + ratio)
        and close > vwap
        and mfi > mfi_buy_threshold
        and close > higher_ema
        and rising
    ):
        return 1
    if (
        close < ema * (1.0 - ratio)
        and close < vwap
        and mfi < mfi_sell_threshold
        and close < higher_ema
        and falling
    ):
        return -1
    return 0


class TwoHundredEmaVwapMfiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 451400 configuration with defaults matching the PineScript source."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 200
    mfi_length: PositiveInt = 14
    buffer_pct: PositiveFloat = 0.2
    mfi_buy_threshold: PositiveFloat = 60.0
    mfi_sell_threshold: PositiveFloat = 40.0
    consecutive_closes: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 300
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639393
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0767


class TwoHundredEmaVwapMfi(Strategy):
    """Build daily bars from 15-minute bars and reproduce 200 EMA, VWAP, and MFI signals.

    Managed runtime (Strategy Refactor V3): every opening is one
    ``capital_fraction_decision`` of ``order_fraction`` (legacy fixed 1 BTC at venue leverage
    10) against the Runtime exposure snapshot. An opposite signal closes the old side
    reduce-only first and opens the new side only from ``on_position_closed`` once flat with
    no pending orders (instead of one double-quantity order). The source has no stop, so a
    ``stop_loss_pct`` loss exit from the actual average fill is checked on every completed
    15-minute bar and closes through a persistent exit latch (cancel orders, reduce-only
    close until flat with nothing pending). A position without an average price is
    latch-closed.
    """

    def __init__(self, config: TwoHundredEmaVwapMfiConfig) -> None:
        super().__init__(config)
        if config.bar_type.spec.timedelta != timedelta(minutes=15):
            raise ValueError("FMZ higherTimeframe=15 requires 15-minute source bars")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_length)
        self.higher_ema = ExponentialMovingAverage(config.ema_length)
        self.daily_day = None
        self.daily_high = 0.0
        self.daily_low = 0.0
        self.daily_close = 0.0
        self.daily_volume = 0.0
        self.sources: deque[float] = deque(maxlen=config.mfi_length + 1)
        self.volumes: deque[float] = deque(maxlen=config.mfi_length + 1)
        self.closes: deque[float] = deque(maxlen=max(config.consecutive_closes, 1))
        self._exit_pending = False
        self._deferred_entry: int | None = None
        self._last_close = 0.0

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
            self._process_source_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._deferred_entry = None
        self._last_close = bar.close.as_double()
        allow_orders = bar.ts_event >= self.config.trade_start_ns
        if self._exit_pending and self._latch_exit():
            allow_orders = False
        elif self._stop_hit(bar):
            self._latch_exit()
            allow_orders = False
        self._process_source_bar(bar, allow_orders=allow_orders)

    def _stop_hit(self, bar: Bar) -> bool:
        """Return True when the completed bar breached the stop from the actual average."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        average = float(positions[0].avg_px_open) if positions else 0.0
        if average <= 0.0:
            return True  # untracked position: fail closed
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= average * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= average * (100.0 + pct)

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if not self._is_flat():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        direction = self._deferred_entry
        if direction is None or self._exit_pending:
            return
        if not self._is_flat() or self._has_pending_orders():
            return
        self._deferred_entry = None
        self._open(direction)

    def _process_source_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        day = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC).date()
        if self.daily_day is not None and day != self.daily_day:
            # Finalize the prior UTC day before adding the new day's first bar to avoid EMA lookahead.
            self._process_completed_day(allow_orders=allow_orders)
            self.daily_day = None
        if self.daily_day is None:
            self.daily_day = day
            self.daily_high = bar.high.as_double()
            self.daily_low = bar.low.as_double()
            self.daily_volume = 0.0
        self.daily_high = max(self.daily_high, bar.high.as_double())
        self.daily_low = min(self.daily_low, bar.low.as_double())
        self.daily_close = bar.close.as_double()
        self.daily_volume += bar.volume.as_double()
        self.higher_ema.update_raw(self.daily_close)

    def _process_completed_day(self, *, allow_orders: bool) -> None:
        close = self.daily_close
        source = close  # The Pine source calls ta.mfi(close, 14), not the default hlc3.
        vwap = (self.daily_high + self.daily_low + close) / 3.0
        self.ema.update_raw(close)
        self.sources.append(source)
        self.volumes.append(self.daily_volume)
        mfi = money_flow_index(list(self.sources), list(self.volumes), self.config.mfi_length)
        if self.ema.initialized and self.higher_ema.initialized and mfi is not None:
            signal = trend_signal(
                close=close,
                prior_closes=list(self.closes),
                ema=self.ema.value,
                vwap=vwap,
                mfi=mfi,
                higher_ema=self.higher_ema.value,
                buffer_pct=self.config.buffer_pct,
                mfi_buy_threshold=self.config.mfi_buy_threshold,
                mfi_sell_threshold=self.config.mfi_sell_threshold,
                consecutive_closes=self.config.consecutive_closes,
            )
            if allow_orders and signal and not self._has_pending_orders():
                self._enter(signal)
        self.closes.append(close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, direction: int) -> None:
        """With pyramiding=0, ignore same-side signals; reversals close first, then open."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if direction == 1 and is_long or direction == -1 and is_short:
            return
        if is_long or is_short:
            self._deferred_entry = direction
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(direction)

    def _open(self, direction: int) -> None:
        quantity = self._qty(self._last_close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.higher_ema.reset()
        self.daily_day = None
        self.sources.clear()
        self.volumes.clear()
        self.closes.clear()
        self._exit_pending = False
        self._deferred_entry = None
        self._last_close = 0.0
