from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def camarilla_h4_l4(high: float, low: float, close: float) -> tuple[float, float]:
    spread = high - low
    h4 = close + spread * 1.1 / 2.0
    l4 = close - spread * 1.1 / 2.0
    return h4, l4


class CamarillaH4EmaBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    ema_period: PositiveInt = 8
    long_loss_ticks: PositiveInt = 170
    long_trail_points_ticks: PositiveInt = 140
    long_trail_offset_ticks: PositiveInt = 1
    short_loss_ticks: PositiveInt = 120
    short_trail_points_ticks: PositiveInt = 110
    short_trail_offset_ticks: PositiveInt = 1
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class CamarillaH4EmaBreakout(Strategy):
    """Camarilla H4/L4 breakout with EMA filter and tick trail exits.

    FMZ index 3109 — 基于卡马利拉通道的突破策略Breakout-Strategy-Based-on-Camarilla-Channels.md.
    Prior-day Camarilla H4/L4 via ``request.security(..., 'D', h4[1])`` approximated with
    subscribed daily bars. Long when ``close > h4``, ``open < h4``, ``ema(8) < close``;
    short symmetric on L4. ``strategy.exit`` trail/loss ticks mapped to price increment.
    Bar TF: source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: CamarillaH4EmaBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_daily_bar_type()
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._h4 = 0.0
        self._l4 = 0.0
        self._pending_daily_hlc: tuple[float, float, float] | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._trail_peak = 0.0
        self._trail_trough = 0.0
        self._trail_armed = False

    def _resolve_daily_bar_type(self) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{self.config.daily_bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None
        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        aggregated: list[BarType] = []
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        if self.daily_composite_bar_type is None:
            self.request_bars(self.daily_bar_type, start=start)
            self.subscribe_bars(self.daily_bar_type)
        else:
            aggregated.append(self.daily_composite_bar_type)
            self.subscribe_bars(self.daily_composite_bar_type)
            self.request_aggregated_bars(aggregated, start=start)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if self._is_daily_bar(data):
            self._on_daily_bar(data)
        elif data.bar_type == self.signal_bar_type:
            self._on_signal_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if self._is_daily_bar(bar):
            self._on_daily_bar(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        self._on_signal_bar(bar, trade=True)

    def _is_daily_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.daily_bar_type:
            return True
        return self.daily_composite_bar_type is not None and bar.bar_type == self.daily_composite_bar_type

    def _on_daily_bar(self, bar: Bar) -> None:
        if self._pending_daily_hlc is not None:
            high, low, close = self._pending_daily_hlc
            self._h4, self._l4 = camarilla_h4_l4(high=high, low=low, close=close)
        self._pending_daily_hlc = (
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _on_signal_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        self._ema.update_raw(close)
        if self._h4 <= 0.0 or self._l4 <= 0.0 or not self._ema.initialized:
            return

        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        ema = float(self._ema.value)

        if trade and not self._has_pending():
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
            if is_long or is_short:
                self._manage_exit(high=high, low=low, is_long=is_long, is_short=is_short)
                is_long = self.portfolio.is_net_long(self.config.instrument_id)
                is_short = self.portfolio.is_net_short(self.config.instrument_id)

            long_sig = close > self._h4 and open_ < self._h4 and ema < close
            short_sig = close < self._l4 and open_ > self._l4 and ema > close
            if long_sig:
                if is_short:
                    self._flatten()
                if not self.portfolio.is_net_long(self.config.instrument_id):
                    self._enter(OrderSide.BUY, close)
            elif short_sig:
                if is_long:
                    self._flatten()
                if not self.portfolio.is_net_short(self.config.instrument_id):
                    self._enter(OrderSide.SELL, close)

    def _tick(self) -> float:
        assert self.instrument is not None
        return float(self.instrument.price_increment)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        tick = self._tick()
        self._entry_price = price
        self._trail_armed = False
        if side == OrderSide.BUY:
            loss = float(self.config.long_loss_ticks) * tick
            trail = float(self.config.long_trail_offset_ticks) * tick
            self._stop_price = price - loss
            self._trail_peak = price
            self._trail_trough = 0.0
        else:
            loss = float(self.config.short_loss_ticks) * tick
            trail = float(self.config.short_trail_offset_ticks) * tick
            self._stop_price = price + loss
            self._trail_trough = price
            self._trail_peak = 0.0

    def _manage_exit(self, *, high: float, low: float, is_long: bool, is_short: bool) -> None:
        tick = self._tick()
        if is_long:
            arm = float(self.config.long_trail_points_ticks) * tick
            trail = float(self.config.long_trail_offset_ticks) * tick
            if not self._trail_armed and high >= self._entry_price + arm:
                self._trail_armed = True
            self._trail_peak = max(self._trail_peak, high)
            if self._trail_armed:
                trail_stop = self._trail_peak - trail
                self._stop_price = max(self._stop_price, trail_stop)
            if low <= self._stop_price:
                self._flatten()
        elif is_short:
            arm = float(self.config.short_trail_points_ticks) * tick
            trail = float(self.config.short_trail_offset_ticks) * tick
            if not self._trail_armed and low <= self._entry_price - arm:
                self._trail_armed = True
            self._trail_trough = min(self._trail_trough, low)
            if self._trail_armed:
                trail_stop = self._trail_trough + trail
                self._stop_price = min(self._stop_price, trail_stop)
            if high >= self._stop_price:
                self._flatten()

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._trail_peak = 0.0
        self._trail_trough = 0.0
        self._trail_armed = False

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
                strategy_slug="camarilla-h4-ema-breakout", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="camarilla-h4-ema-breakout", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity
    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        if self.daily_composite_bar_type is not None:
            self.unsubscribe_bars(self.daily_composite_bar_type)
        elif self.daily_bar_type != self.signal_bar_type:
            self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._h4 = 0.0
        self._l4 = 0.0
        self._pending_daily_hlc = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._trail_peak = 0.0
        self._trail_trough = 0.0
        self._trail_armed = False

        return True
