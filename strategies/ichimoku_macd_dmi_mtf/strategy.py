from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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

STRATEGY_SLUG = "ichimoku-macd-dmi-mtf"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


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


class _MacdEmaSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.line = 0.0
        self.signal = 0.0

    @property
    def initialized(self) -> bool:
        return self._fast.initialized and self._slow.initialized and self._signal.initialized

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.line = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.line)
        if self._signal.initialized:
            self.signal = float(self._signal.value)

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.line = 0.0
        self.signal = 0.0


class _Dmi:
    def __init__(self, length: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.plus = 0.0
        self.minus = 0.0
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        self.plus = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        self.minus = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = self.plus + self.minus
        dx = abs(self.plus - self.minus) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self.plus = self.minus = self.adx = 0.0
        self._initialized = False


@dataclass
class _TfSnapshot:
    span_a: float = 0.0
    macd: float = 0.0
    signal: float = 0.0
    plus: float = 0.0
    minus: float = 0.0
    adx: float = 0.0
    ready: bool = False


class IchimokuMacdDmiMtfConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    m15_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    h4_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    dmi_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38
    warmup_days: PositiveInt = 60


class IchimokuMacdDmiMtf(Strategy):
    """Multi-timeframe Ichimoku span-A, MACD, and DMI sticky entries.

    FMZ index 3277 (Multi-Timeframe-Ichimoku-MACD-and-DMI-Combined-Strategy.md).
    Buy when chart close is above M15/H1/H4 span A with H1/M15 MACD and DMI
    filters; sell is the mirror. Opposite bundle flips via ``strategy.entry``.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL`` plus native 5m/15m/4h feeds.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot
    (order_fraction 0.3 replaces notional_fraction). A reversal closes
    reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. The added
    ``stop_loss_pct`` is checked from the actual average fill on completed bars;
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuMacdDmiMtfConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.m15_bar_type = _derive_bar_type(config.instrument_id, config.m15_bar_spec)
        self.h4_bar_type = _derive_bar_type(config.instrument_id, config.h4_bar_spec)
        self._m15 = self._new_tf_state()
        self._h1 = self._new_tf_state()
        self._h4 = self._new_tf_state()

    def _new_tf_state(self) -> dict[str, object]:
        return {
            "tenkan": _DonchianMid(9),
            "kijun": _DonchianMid(26),
            "senkou_b": _DonchianMid(52),
            "macd": _MacdEmaSignal(12, 26, 9),
            "dmi": _Dmi(int(self.config.dmi_length)),
            "snap": _TfSnapshot(),
        }

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (
            self.signal_bar_type,
            self.m15_bar_type,
            self.h4_bar_type,
        ):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._route_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        self._route_bar(bar)
        if bar.bar_type != self.signal_bar_type:
            return
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        buy, sell = self._conditions(bar.close.as_double())
        if self._has_pending() or (not buy and not sell):
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        if buy and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif sell and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _route_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.m15_bar_type:
            self._advance_tf(self._m15, bar)
        elif bar.bar_type == self.signal_bar_type:
            self._advance_tf(self._h1, bar)
        elif bar.bar_type == self.h4_bar_type:
            self._advance_tf(self._h4, bar)

    def _advance_tf(self, state: dict[str, object], bar: Bar) -> None:
        tenkan: _DonchianMid = state["tenkan"]  # type: ignore[assignment]
        kijun: _DonchianMid = state["kijun"]  # type: ignore[assignment]
        senkou_b: _DonchianMid = state["senkou_b"]  # type: ignore[assignment]
        macd: _MacdEmaSignal = state["macd"]  # type: ignore[assignment]
        dmi: _Dmi = state["dmi"]  # type: ignore[assignment]
        snap: _TfSnapshot = state["snap"]  # type: ignore[assignment]
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        tenkan.update(high, low)
        kijun.update(high, low)
        senkou_b.update(high, low)
        macd.update(close)
        dmi.update(high, low, close)
        if (
            tenkan.initialized
            and kijun.initialized
            and senkou_b.initialized
            and macd.initialized
            and dmi.initialized
        ):
            assert tenkan.value is not None and kijun.value is not None
            snap.span_a = (tenkan.value + kijun.value) / 2.0
            snap.macd = macd.line
            snap.signal = macd.signal
            snap.plus = dmi.plus
            snap.minus = dmi.minus
            snap.adx = dmi.adx
            snap.ready = True

    def _conditions(self, close: float) -> tuple[bool, bool]:
        m15: _TfSnapshot = self._m15["snap"]  # type: ignore[assignment]
        h1: _TfSnapshot = self._h1["snap"]  # type: ignore[assignment]
        h4: _TfSnapshot = self._h4["snap"]  # type: ignore[assignment]
        if not (m15.ready and h1.ready and h4.ready):
            return False, False
        adx_min = float(self.config.adx_threshold)
        buy_h1 = (
            close > m15.span_a
            and close > h1.span_a
            and close > h4.span_a
            and h1.macd > h1.signal
            and h1.macd > 0.0
            and h1.signal > 0.0
            and h1.plus > h1.minus
            and h1.adx >= adx_min
        )
        buy_m15 = (
            close > m15.span_a
            and close > h1.span_a
            and close > h4.span_a
            and m15.macd > 0.0
            and m15.plus > m15.minus
            and m15.adx >= adx_min
        )
        sell_h1 = (
            close < m15.span_a
            and close < h1.span_a
            and close < h4.span_a
            and h1.macd < h1.signal
            and h1.macd < 0.0
            and h1.signal < 0.0
            and h1.minus > h1.plus
            and h1.adx >= adx_min
        )
        sell_m15 = (
            close < m15.span_a
            and close < h1.span_a
            and close < h4.span_a
            and m15.macd < 0.0
            and m15.minus > m15.plus
            and m15.adx >= adx_min
        )
        return buy_h1 and buy_m15, sell_h1 and sell_m15

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._pending_reversal = None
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
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # ------------------------------------------------------------ V3 openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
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
        for bar_type in (
            self.signal_bar_type,
            self.m15_bar_type,
            self.h4_bar_type,
        ):
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        for state in (self._m15, self._h1, self._h4):
            for key in ("tenkan", "kijun", "senkou_b", "macd", "dmi"):
                obj = state[key]
                obj.reset()  # type: ignore[union-attr]
            state["snap"] = _TfSnapshot()
        self._pending_reversal = None
        self._exit_pending = False
