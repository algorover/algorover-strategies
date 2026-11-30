from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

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

STRATEGY_SLUG = "ichimoku-tenkan-macd-reversal"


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


class _MacdEmaSignal:
    """Pine v5 ``ta.macd``: EMA fast/slow and EMA signal line."""

    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.macd = 0.0
        self.signal = 0.0
        self._initialized = False

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.macd = self._fast.value - self._slow.value
        self._signal.update_raw(self.macd)
        if not self._signal.initialized:
            return
        self.signal = self._signal.value
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.macd = self.signal = 0.0
        self._initialized = False


class IchimokuTenkanMacdReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 190
    senkou_period: PositiveInt = 52
    macd_fast: PositiveInt = 3
    macd_slow: PositiveInt = 10
    macd_signal: PositiveInt = 9
    tenkan_lag: PositiveInt = 2
    macd_cross_lag: PositiveInt = 3
    weekly_open_lag_bars: PositiveInt = 504
    dont_trade_weekends: bool = True
    exit_at_end_of_day: bool = True
    day_exit_hour: PositiveInt = 23
    exit_on_friday: bool = True
    friday_exit_hour: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90


class IchimokuTenkanMacdReversal(Strategy):
    """Weekly-open bias plus lagged Tenkan and delayed MACD reversal entries.

    FMZ index 2972 — Ichimoku-and-MACD-Trend-Reversal-Trading-Strategy.md. Executable
    Pine uses ``request.security(..., \"W\", open)[3]`` vs ``Tenkan[2]`` and MACD
    cross events ``[3]`` bars later. On 1h bars ``weekly_open_lag_bars=504`` (3
    weeks) substitutes the weekly open; Tenkan/Kijun/Senkou inputs beyond Tenkan
    are unused in Pine. Session filters (weekends, daily 23:04, Friday 20:40) gate
    new orders via bar UTC timestamps. ProfitTarget/StopLoss/ExitAfterBars inputs
    are not wired in Pine and are omitted.

    Changelog:
    - 2026-08-12: ``strategy.order(..., qty=1)`` from an opposite position only
      flats (buy/sell 1 lot); do not same-bar flip into the new side.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot; an opposite
    signal only closes reduce-only. The added ``stop_loss_pct`` is checked from
    the actual average fill on every completed bar (session gates do not apply);
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuTenkanMacdReversalConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._tenkan = _DonchianMid(int(config.tenkan_period))
        self._macd = _MacdEmaSignal(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        lag = int(config.tenkan_lag)
        self._tenkan_hist: deque[float] = deque(maxlen=lag + 1)
        cross_hist = int(config.macd_cross_lag) + 1
        self._macd_crossunder_hist: deque[bool] = deque(maxlen=cross_hist)
        self._macd_crossover_hist: deque[bool] = deque(maxlen=cross_hist)
        self._opens: deque[float] = deque(maxlen=int(config.weekly_open_lag_bars) + 1)
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._macd_ready = False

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
        signals = self._advance(bar)
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if signals is None or self._has_pending():
            return
        if not self._orders_allowed(bar):
            return

        long_sig, short_sig = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        # Pine strategy.order qty=1: from short, a buy covers to flat; entry needs
        # a later signal while flat (not IsLong / not IsShort only).
        if long_sig and self.config.allow_long and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and self.config.allow_short and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            else:
                self._enter(OrderSide.SELL, close)

    def _orders_allowed(self, bar: Bar) -> bool:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        if self.config.dont_trade_weekends and ts.weekday() >= 5:
            return False
        if self.config.exit_at_end_of_day and ts.hour >= int(self.config.day_exit_hour):
            return False
        if self.config.exit_on_friday and ts.weekday() == 4 and ts.hour >= int(
            self.config.friday_exit_hour
        ):
            return False
        return True

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_px = bar.open.as_double()
        self._tenkan.update(high, low)
        self._opens.append(open_px)
        self._macd.update(close)

        if (
            not self._tenkan.initialized
            or not self._macd.initialized
            or len(self._opens) < self._opens.maxlen
        ):
            if self._macd.initialized:
                self._prev_macd = self._macd.macd
                self._prev_signal = self._macd.signal
                self._macd_ready = True
            return None

        tenkan_now = self._tenkan.value
        assert tenkan_now is not None
        self._tenkan_hist.append(tenkan_now)
        if len(self._tenkan_hist) < self._tenkan_hist.maxlen:
            self._prev_macd = self._macd.macd
            self._prev_signal = self._macd.signal
            return None

        tenkan_lagged = self._tenkan_hist[0]
        weekly_open = self._opens[0]

        crossunder = self._macd_ready and self._prev_macd >= self._prev_signal and self._macd.macd < self._macd.signal
        crossover = self._macd_ready and self._prev_macd <= self._prev_signal and self._macd.macd > self._macd.signal
        self._macd_crossunder_hist.append(crossunder)
        self._macd_crossover_hist.append(crossover)

        lag = int(self.config.macd_cross_lag)
        macd_under_lagged = len(self._macd_crossunder_hist) == self._macd_crossunder_hist.maxlen and self._macd_crossunder_hist[0]
        macd_over_lagged = len(self._macd_crossover_hist) == self._macd_crossover_hist.maxlen and self._macd_crossover_hist[0]

        long_sig = weekly_open > tenkan_lagged and macd_under_lagged
        short_sig = weekly_open < tenkan_lagged and macd_over_lagged

        self._prev_macd = self._macd.macd
        self._prev_signal = self._macd.signal
        self._macd_ready = True
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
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

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()

    # ------------------------------------------------------------ V3 openings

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._tenkan.reset()
        self._macd.reset()
        self._tenkan_hist.clear()
        self._macd_crossunder_hist.clear()
        self._macd_crossover_hist.clear()
        self._opens.clear()
        self._prev_macd = self._prev_signal = 0.0
        self._macd_ready = False
        self._exit_pending = False
