from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _AtrTrail:
    def __init__(self, atr_period: int, key: float) -> None:
        self._atr = _WilderRma(atr_period)
        self._key = key
        self.value: float | None = None
        self._prev_src: float | None = None
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float, src: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        atr_val = self._atr.update(tr)
        self._prev_close = close
        if atr_val is None:
            self._prev_src = src
            return
        n_loss = self._key * atr_val
        prior = 0.0 if self.value is None else self.value
        prior_src = src if self._prev_src is None else self._prev_src
        if src > prior and prior_src > prior:
            self.value = max(prior, src - n_loss)
        elif src < prior and prior_src < prior:
            self.value = min(prior, src + n_loss)
        elif src > prior:
            self.value = src - n_loss
        else:
            self.value = src + n_loss
        self._prev_src = src

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._atr.reset()
        self.value = None
        self._prev_src = None
        self._prev_close = None


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class AtrTrailCrossLongCloseConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_key: PositiveFloat = 1.0
    atr_period: PositiveInt = 30
    use_heikin_ashi: bool = False
    warmup_days: PositiveInt = 60


class AtrTrailCrossLongClose(Strategy):
    """ATR trailing stop crossed by close for long entry and close-only exit.

    FMZ index 5579 (Quantitative-Long-Short-Trend-Tracking-Dynamic-Stop-Loss-Strategy.md).
    Pine: ``buy = src > trail and crossover(ema(src,1), trail)`` opens long;
    ``sell = src < trail and crossover(trail, ema(src,1))`` closes long only.
    Optional Heikin-Ashi ``src`` (default off). Source ``period: 3h`` unsupported on
    Binance futures → ``1-HOUR-LAST-EXTERNAL``; ``atr_period`` 10 → 30 (×3 bar ratio).
    """

    def __init__(self, config: AtrTrailCrossLongCloseConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._trail = _AtrTrail(int(config.atr_period), float(config.atr_key))
        self._prev_close: float | None = None
        self._prev_trail: float | None = None
        self._ha_open: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy_sig, sell_sig = self._advance(bar, trade=True)
        if self._has_pending() or (not buy_sig and not sell_sig):
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        close = bar.close.as_double()
        if buy_sig and not is_long:
            self._enter(OrderSide.BUY, close)
        elif sell_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _src(self, bar: Bar) -> float:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        if not self.config.use_heikin_ashi:
            return c
        ha_close = (o + h + l + c) / 4.0
        if self._ha_open is None:
            self._ha_open = (o + c) / 2.0
        ha_open = self._ha_open
        self._ha_open = (ha_open + ha_close) / 2.0
        return ha_close

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        del trade
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        src = self._src(bar)
        prev_close = self._prev_close
        prev_trail = self._prev_trail
        self._trail.update(high, low, close, src)
        trail = self._trail.value
        buy_sig = sell_sig = False
        if prev_close is not None and prev_trail is not None and trail is not None:
            buy_sig = src > trail and _crossed_over(prev_close, prev_trail, src, trail)
            sell_sig = src < trail and _crossed_over(prev_trail, prev_close, trail, src)
        if trail is not None:
            self._prev_trail = trail
        self._prev_close = src
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=self.config.max_equivalent_leverage, price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            validate_order_minimums(quantity=float(quantity), price=price, contract_multiplier=float(self.instrument.multiplier))
            emit_order_sizing_approved(strategy_slug=self.__class__.__name__, context={"price": price, "quantity": float(quantity), "current_equity": equity, "current_gross_exposure": gross, "reserved_open_order_exposure": reserved})
            return quantity
        except (OrderSizingError, ValueError) as error:
            if isinstance(error, OrderSizingError):
                emit_order_sizing_rejection(strategy_slug=self.__class__.__name__, error=error, context={"price": price})
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._trail.reset()
        self._prev_close = None
        self._prev_trail = None
        self._ha_open = None
