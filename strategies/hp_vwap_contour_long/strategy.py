from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

from collections import deque
from datetime import datetime, timezone

from nautilus_trader.indicators import AverageTrueRange, MovingAverageType

STRATEGY_SLUG = "hp-vwap-contour-long"


def _hp_filter(values: list[float], lam: float) -> list[float]:
    """Hodrick-Prescott smoother matching the FMZ Pine tridiagonal solve."""
    leng = len(values)
    if leng < 2:
        return list(values)
    ll1 = leng - 1
    ll2 = leng - 2
    a = [lam * -4.0] * leng
    b = list(values)
    c = [lam * -4.0] * leng
    d = [lam * 6.0 + 1.0] * leng
    e = [lam] * leng
    f = [lam] * leng
    d[0] = lam + 1.0
    d[ll1] = lam + 1.0
    d[1] = lam * 5.0 + 1.0
    d[ll2] = lam * 5.0 + 1.0
    c[0] = lam * -2.0
    c[ll2] = lam * -2.0
    a[0] = lam * -2.0
    a[ll2] = lam * -2.0

    r = a[0]
    s = a[1]
    t = e[0]
    for i in range(1, ll2 + 1):
        xmult = r / d[i - 1]
        d[i] = d[i] - xmult * c[i - 1]
        c[i] = c[i] - xmult * f[i - 1]
        b[i] = b[i] - xmult * b[i - 1]
        xmult = t / d[i - 1]
        r = s - xmult * c[i - 1]
        d[i + 1] = d[i + 1] - xmult * f[i - 1]
        b[i + 1] = b[i + 1] - xmult * b[i - 1]
        s = a[i + 1]
        t = e[i]

    xmult = r / d[ll2]
    d[ll1] = d[ll1] - xmult * c[ll2]
    x = [0.0] * leng
    x[ll1] = (b[ll1] - xmult * b[ll2]) / d[ll1]
    x[ll2] = (b[ll2] - c[ll2] * x[ll1]) / d[ll2]
    for j in range(leng - 3):
        i = leng - 3 - j
        x[i] = (b[i] - f[i] * x[i + 2] - c[i] * x[i + 1]) / d[i]
    return x


class HpVwapContourLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hp_lambda: PositiveFloat = 1000.0
    hp_length: PositiveInt = 100
    stop_atr_mult: PositiveFloat = 1.0
    risk_reward: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HpVwapContourLong(Strategy):
    """HP trend VWAP crossover long entries with ATR bracket exits.

    FMZ index 4015 — 多时标自适应震荡轮廓跟踪策略LPB-Microcycles-Adaptive-Oscillation-Contour-Tracking-Strategy.md.
    Executable Pine: Hodrick-Prescott filter on ``ohlc4``, session VWAP of HP values, long on
    ``crossover(av, ohlc4)`` only (short cross defined but never entered). Source ``period: 1h``.
    Pine VWAP session uses ``1`` minute boundaries; port resets VWAP each UTC hour on the signal
    feed (Binance no unsupported TF remap).
    2026-08-18 review: HP filter input order matches Pine ``src[i]`` (newest-first) before taking
    ``x[0]``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source ATR stop (below the entry-bar or prior low) and
    ``risk_reward`` target are fixed when the entry order is submitted; a completed bar
    touching either cancels open orders and closes reduce-only through a latch until flat
    with nothing pending. The ATR stop cannot be rebuilt after a restart, so an open long
    without bracket state or without a strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, bracket exit latch and
    restart protection.
    """

    def __init__(self, config: HpVwapContourLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lookback = int(config.hp_length)
        self._ohlc4: deque[float] = deque(maxlen=lookback)
        self._volume: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=2)
        self._atr = AverageTrueRange(14, ma_type=MovingAverageType.WILDER)
        self._session_key: tuple[int, int, int, int] | None = None
        self._vwap_sum = 0.0
        self._volume_sum = 0.0
        self._vwap = 0.0
        self._prev_vwap = 0.0
        self._prev_ohlc4 = 0.0
        self._stop_price = 0.0
        self._target_price = 0.0
        self._exit_pending = False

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
        long_signal = self._advance(bar, trade=True)
        self._act(long_signal, bar)

    def _act(self, long_signal: bool, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        exit_hit = is_long and self._bracket_hit(high=high, low=low)
        if exit_hit:
            self._clear_brackets()
        if self._exit_pending or exit_hit:
            if self._latch_exit(is_long):
                return
            is_long = False

        if long_signal and not is_long and not self._has_pending():
            close = bar.close.as_double()
            stop_size = float(self._atr.value) * float(self.config.stop_atr_mult)
            prev_low = self._lows[-2] if len(self._lows) >= 2 else low
            stop = (low - stop_size) if low < prev_low else (prev_low - stop_size)
            risk = close - stop
            if self._enter(OrderSide.BUY, close) and risk > 0.0:
                self._stop_price = stop
                self._target_price = close + risk * float(self.config.risk_reward)

    def _session_id(self, bar: Bar) -> tuple[int, int, int, int]:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return (ts.year, ts.month, ts.day, ts.hour)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        ohlc4 = (open_ + high + low + close) / 4.0
        self._atr.update_raw(high, low, close)
        self._lows.append(low)
        self._ohlc4.append(ohlc4)
        self._volume.append(volume)

        session = self._session_id(bar)
        if self._session_key != session:
            self._session_key = session
            self._vwap_sum = 0.0
            self._volume_sum = 0.0

        if len(self._ohlc4) < int(self.config.hp_length):
            self._prev_vwap = self._vwap
            self._prev_ohlc4 = ohlc4
            return False

        hp_series = _hp_filter(
            list(reversed(self._ohlc4)),
            float(self.config.hp_lambda),
        )
        hp = hp_series[0]
        self._vwap_sum += hp * volume
        self._volume_sum += volume
        if self._volume_sum > 0.0:
            self._vwap = self._vwap_sum / self._volume_sum

        long_signal = False
        if trade and self._atr.initialized and self._prev_vwap > 0.0:
            long_signal = self._prev_vwap <= self._prev_ohlc4 and self._vwap > ohlc4

        self._prev_vwap = self._vwap
        self._prev_ohlc4 = ohlc4
        return long_signal

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or self._stop_price <= 0.0:
            # No strategy position record or no ATR stop state (e.g. after a restart):
            # the entry-time ATR stop cannot be rebuilt, so exit rather than hold it.
            return True
        stop_hit = low <= self._stop_price
        target_hit = self._target_price > 0.0 and high >= self._target_price
        return stop_hit or target_hit

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._target_price = 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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

    # --- Strategy Refactor V3 order handling ------------------------------------------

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ohlc4.clear()
        self._volume.clear()
        self._lows.clear()
        self._atr.reset()
        self._session_key = None
        self._vwap_sum = 0.0
        self._volume_sum = 0.0
        self._vwap = 0.0
        self._prev_vwap = 0.0
        self._prev_ohlc4 = 0.0
        self._clear_brackets()
        self._exit_pending = False
