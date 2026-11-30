from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-rsi-macd-kst-tp-long"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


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


class IchimokuRsiMacdKstTpLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_length: PositiveInt = 9
    kijun_length: PositiveInt = 26
    senkou_b_length: PositiveInt = 26
    displacement: PositiveInt = 26
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    kst_roc_1: PositiveInt = 10
    kst_roc_2: PositiveInt = 15
    kst_roc_3: PositiveInt = 20
    kst_roc_4: PositiveInt = 30
    kst_signal_length: PositiveInt = 9
    take_profit_pct: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class IchimokuRsiMacdKstTpLong(Strategy):
    """Ichimoku cloud entry with RSI, MACD, and KST confirmation long.

    FMZ index 3958 (多指标结合期权交易策略-Multi-Indicator-Options-Trading-Strategy.md).
    Long when price crosses into green cloud from below with RSI below overbought,
    MACD above signal, and weighted KST above its SMA; exit at 30% profit on entry
    price. Options framing mapped to perp long. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract (V3): one long netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The added
    ``stop_loss_pct`` is checked from the actual average fill on completed bars;
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuRsiMacdKstTpLongConfig) -> None:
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
        self._tenkan = _DonchianMid(int(config.tenkan_length))
        self._kijun = _DonchianMid(int(config.kijun_length))
        self._senkou_b = _DonchianMid(int(config.senkou_b_length))
        disp = int(config.displacement)
        self._span_a_hist: deque[float] = deque(maxlen=disp + 2)
        self._prev_close: float | None = None
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast: float | None = None
        self._macd_slow: float | None = None
        self._macd_signal: float | None = None
        roc_max = max(
            int(config.kst_roc_1),
            int(config.kst_roc_2),
            int(config.kst_roc_3),
            int(config.kst_roc_4),
        )
        self._closes: deque[float] = deque(maxlen=roc_max + 2)
        self._kst_hist: deque[float] = deque(maxlen=int(config.kst_signal_length))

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
        close = bar.close.as_double()
        if self._exit_pending or self._stop_breached(bar):
            self._advance(bar, trade=False)
            self._run_exit_latch()
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and self._profit_target_hit(close):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False

        entry_sig = self._advance(bar, trade=True)
        if entry_sig and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, close)

    def _profit_target_hit(self, close: float) -> bool:
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            return False
        target = float(self.config.take_profit_pct) / 100.0
        return close >= entry * (1.0 + target)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _roc(self, period: int, close: float) -> float | None:
        if len(self._closes) <= period:
            return None
        old = self._closes[-1 - period]
        if old == 0.0:
            return 0.0
        return 100.0 * (close - old) / old

    def _kst_and_signal(self, close: float) -> tuple[float | None, float | None]:
        r1 = self._roc(int(self.config.kst_roc_1), close)
        r2 = self._roc(int(self.config.kst_roc_2), close)
        r3 = self._roc(int(self.config.kst_roc_3), close)
        r4 = self._roc(int(self.config.kst_roc_4), close)
        if r1 is None or r2 is None or r3 is None or r4 is None:
            return None, None
        kst = r1 * 1.0 + r2 * 2.0 + r3 * 3.0 + r4 * 4.0
        self._kst_hist.append(kst)
        sig_len = int(self.config.kst_signal_length)
        if len(self._kst_hist) < sig_len:
            return kst, None
        signal = sum(list(self._kst_hist)[-sig_len:]) / sig_len
        return kst, signal

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        self._prev_close = close
        self._closes.append(close)

        self._tenkan.update(high, low)
        self._kijun.update(high, low)
        self._senkou_b.update(high, low)
        if (
            not self._tenkan.initialized
            or not self._kijun.initialized
            or not self._senkou_b.initialized
        ):
            return False

        tenkan = self._tenkan.value
        kijun = self._kijun.value
        senkou_b = self._senkou_b.value
        assert tenkan is not None and kijun is not None and senkou_b is not None
        span_a = (tenkan + kijun) / 2.0
        self._span_a_hist.append(span_a)

        self._rsi.update_raw(close)
        self._macd_fast = _ema_next(self._macd_fast, close, int(self.config.macd_fast_length))
        self._macd_slow = _ema_next(self._macd_slow, close, int(self.config.macd_slow_length))
        if self._macd_fast is None or self._macd_slow is None:
            return False
        macd_line = self._macd_fast - self._macd_slow
        self._macd_signal = _ema_next(
            self._macd_signal,
            macd_line,
            int(self.config.macd_signal_length),
        )
        kst, kst_signal = self._kst_and_signal(close)

        disp = int(self.config.displacement)
        if (
            prev_close is None
            or len(self._span_a_hist) <= disp
            or not self._rsi.initialized
            or self._macd_signal is None
            or kst is None
            or kst_signal is None
        ):
            return False

        span_a_disp = list(self._span_a_hist)[-1 - disp]
        cloud_green = span_a > senkou_b
        entered_cloud = prev_close < span_a_disp and close > span_a_disp
        rsi_ok = float(self._rsi.value) < float(self.config.rsi_overbought)
        macd_bull = macd_line > self._macd_signal
        kst_bull = kst > kst_signal

        if not trade:
            return False
        return entered_cloud and cloud_green and rsi_ok and macd_bull and kst_bull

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
        self._tenkan = _DonchianMid(int(self.config.tenkan_length))
        self._kijun = _DonchianMid(int(self.config.kijun_length))
        self._senkou_b = _DonchianMid(int(self.config.senkou_b_length))
        self._span_a_hist.clear()
        self._prev_close = None
        self._rsi.reset()
        self._macd_fast = None
        self._macd_slow = None
        self._macd_signal = None
        self._closes.clear()
        self._kst_hist.clear()
        self._exit_pending = False
