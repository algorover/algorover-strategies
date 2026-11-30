from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "nnfx-hma-ssl-tdfi"


def swma(values: list[float]) -> float | None:
    if len(values) < 4:
        return None
    a, b, c, d = values[-4:]
    return (a + 2.0 * b + 2.0 * c + d) / 6.0


def wma_last(values: list[float], period: int) -> float | None:
    if len(values) < period or period <= 0:
        return None
    window = values[-period:]
    weights = range(1, period + 1)
    denom = sum(weights)
    return sum(v * w for v, w in zip(window, weights)) / denom


def hull_ma(closes: list[float], raw_hist: list[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_len = max(1, int(round(math.sqrt(length))))
    wma_half = wma_last(closes, half)
    wma_full = wma_last(closes, length)
    if wma_half is None or wma_full is None:
        return None
    raw = 2.0 * wma_half - wma_full
    raw_hist.append(raw)
    return wma_last(raw_hist, sqrt_len)


def ssl_levels(
    *,
    close: float,
    sma_high: float,
    sma_low: float,
    prev_hlv: int,
) -> tuple[int, float, float]:
    if close > sma_high:
        hlv = 1
    elif close < sma_low:
        hlv = -1
    else:
        hlv = prev_hlv
    if hlv < 0:
        return hlv, sma_low, sma_high
    return hlv, sma_high, sma_low


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def pair_window(a_hist: deque[bool], b_hist: deque[bool]) -> bool:
    a0 = a_hist[-1] if a_hist else False
    a1 = a_hist[-2] if len(a_hist) > 1 else a0
    b0 = b_hist[-1] if b_hist else False
    b1 = b_hist[-2] if len(b_hist) > 1 else b0
    return (a0 and b0) or (a1 and b0) or (a1 and b1) or (a0 and b1)


class NnfxHmaSslTdfiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hma_length: PositiveInt = 20
    ssl_period: PositiveInt = 10
    atr_length: PositiveInt = 14
    sl_multiplier: PositiveFloat = 1.5
    tp_multiplier: PositiveFloat = 1.0
    tdfi_lookback: PositiveInt = 4
    filter_high: float = 0.05
    filter_low: float = -0.05
    rvi_length: PositiveInt = 4
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class NnfxHmaSslTdfi(Strategy):
    """NNFX modular entry: HMA baseline, SSL confirm, TDFI volume, RVI exit.

    FMZ index 3025 (Momentum-Breakout-Trading-Strategy-Based-on-Price-Breakout-and-Mean-Reversion.md).
    Executable Pine: enter when baseline+SSL align within one bar and TDFI passes
    filter with price within 1 ATR of baseline; exit on RVI cross or baseline/SSL
    flip.     L1/S1 ATR brackets (1.5 SL / 1 TP) replace pyramiding L2/S2 legs.
    Source backtest period 1d; bar_type 1-DAY-LAST-EXTERNAL.

    Changelog 2026-08-13: HMA outer WMA uses rolling hull-raw series; RVI signal
    line is SWMA of RVI (Pine sig = swma(rvi)), not SWMA of price momentum.

    Changelog 2026-09-26: Strategy Refactor V3. One position sized by the shared
    managed capital-fraction decision against the Runtime exposure snapshot
    (``order_fraction`` replaces the account-balance ``notional_fraction``). A
    close (reversal, take-profit or exit signal) followed by an entry signal on
    the same bar defers the new entry until flat with nothing pending. The
    source ATR stop (``sl_multiplier``) is kept; its breach, or a position
    without recorded bracket levels (e.g. after a restart), cancels open orders
    and latches reduce-only closes until flat with no entry on that path.
    """

    def __init__(self, config: NnfxHmaSslTdfiConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.sl_multiplier <= 100.0:
            raise ValueError("sl_multiplier must be between 0.1 and 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_length)
        self.sma_high = SimpleMovingAverage(config.ssl_period)
        self.sma_low = SimpleMovingAverage(config.ssl_period)
        self._closes: deque[float] = deque(maxlen=config.hma_length + 10)
        self._hull_raw: list[float] = []
        self._hlv = 0
        self._prev_ssl_up = 0.0
        self._prev_ssl_down = 0.0
        self._mma = ExponentialMovingAverage(config.tdfi_lookback)
        self._smma = ExponentialMovingAverage(config.tdfi_lookback)
        self._prev_mma: float | None = None
        self._prev_smma: float | None = None
        self._tdf_hist: deque[float] = deque(maxlen=config.tdfi_lookback * 3 + 2)
        self._co: deque[float] = deque(maxlen=config.rvi_length + 8)
        self._hl: deque[float] = deque(maxlen=config.rvi_length + 8)
        self._swma_co_out: deque[float] = deque(maxlen=config.rvi_length + 4)
        self._swma_hl_out: deque[float] = deque(maxlen=config.rvi_length + 4)
        self._rvi_hist: deque[float] = deque(maxlen=config.rvi_length + 8)
        self._prev_rvi: float | None = None
        self._prev_sig: float | None = None
        self._base_long_hist: deque[bool] = deque(maxlen=2)
        self._base_short_hist: deque[bool] = deque(maxlen=2)
        self._confirm_long_hist: deque[bool] = deque(maxlen=2)
        self._confirm_short_hist: deque[bool] = deque(maxlen=2)
        self._volume_long_hist: deque[bool] = deque(maxlen=2)
        self._volume_short_hist: deque[bool] = deque(maxlen=2)
        self._base_confirm_long_hist: deque[bool] = deque(maxlen=2)
        self._base_confirm_short_hist: deque[bool] = deque(maxlen=2)
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._update(bar)
        if signals is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (
            (is_long or is_short) and self._stop_hit(long=is_long, high=high, low=low)
        ):
            self._latch_exit()
            return
        if self._has_pending():
            return

        closing = False
        if is_long and self._take_profit_hit(long=True, high=high, low=low):
            self._flatten()
            is_long, closing = False, True
        elif is_short and self._take_profit_hit(long=False, high=high, low=low):
            self._flatten()
            is_short, closing = False, True

        if is_long and signals["exit_long"]:
            self._flatten()
            is_long, closing = False, True
        elif is_short and signals["exit_short"]:
            self._flatten()
            is_short, closing = False, True

        if signals["enter_long"] and signals["atr_check"]:
            if is_short:
                self._flatten()
                self._open(OrderSide.BUY, close, signals["atr"], deferred=True)
            elif not is_long:
                self._open(OrderSide.BUY, close, signals["atr"], deferred=closing)
        elif signals["enter_short"] and signals["atr_check"]:
            if is_long:
                self._flatten()
                self._open(OrderSide.SELL, close, signals["atr"], deferred=True)
            elif not is_short:
                self._open(OrderSide.SELL, close, signals["atr"], deferred=closing)

    def _update(self, bar: Bar) -> dict | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        self._closes.append(close)
        baseline = hull_ma(list(self._closes), self._hull_raw, int(self.config.hma_length))
        self.atr.update_raw(high, low, close)
        self.sma_high.update_raw(high)
        self.sma_low.update_raw(low)

        prev_ssl_up, prev_ssl_down = self._prev_ssl_up, self._prev_ssl_down
        confirm_long = confirm_short = False
        if self.sma_high.initialized and self.sma_low.initialized:
            self._hlv, ssl_up, ssl_down = ssl_levels(
                close=close,
                sma_high=float(self.sma_high.value),
                sma_low=float(self.sma_low.value),
                prev_hlv=self._hlv,
            )
            confirm_long = crossed_over(prev_ssl_up, prev_ssl_down, ssl_up, ssl_down)
            confirm_short = crossed_under(prev_ssl_up, prev_ssl_down, ssl_up, ssl_down)
            self._prev_ssl_up, self._prev_ssl_down = ssl_up, ssl_down

        prev_mma = self._prev_mma
        prev_smma = self._prev_smma
        self._mma.update_raw(close * 1000.0)
        if self._mma.initialized:
            self._smma.update_raw(float(self._mma.value))
        volume_long = volume_short = False
        if self._mma.initialized and self._smma.initialized and prev_mma is not None and prev_smma is not None:
            mma = float(self._mma.value)
            smma = float(self._smma.value)
            impetmma = mma - prev_mma
            impetsmma = smma - prev_smma
            divma = abs(mma - smma)
            averimpet = (impetmma + impetsmma) / 2.0
            tdf = divma * (averimpet**3)
            self._tdf_hist.append(tdf)
            denom = max((abs(v) for v in self._tdf_hist), default=0.0)
            ntdf = 0.0 if denom == 0.0 else tdf / denom
            volume_long = ntdf > float(self.config.filter_high)
            volume_short = float(self.config.filter_low) > ntdf
            self._prev_mma = mma
            self._prev_smma = smma

        self._co.append(close - open_)
        self._hl.append(high - low)
        swma_co = swma(list(self._co))
        swma_hl = swma(list(self._hl))
        exit_long = exit_short = False
        if swma_co is not None and swma_hl is not None:
            self._swma_co_out.append(swma_co)
            self._swma_hl_out.append(swma_hl)
            rlen = int(self.config.rvi_length)
            if len(self._swma_co_out) >= rlen and len(self._swma_hl_out) >= rlen:
                rvi = sum(list(self._swma_co_out)[-rlen:]) / sum(list(self._swma_hl_out)[-rlen:])
                self._rvi_hist.append(rvi)
                sig = swma(list(self._rvi_hist))
                if sig is None:
                    sig = rvi
                if self._prev_rvi is not None and self._prev_sig is not None:
                    exit_short = crossed_over(self._prev_rvi, self._prev_sig, rvi, sig)
                    exit_long = crossed_over(self._prev_sig, self._prev_rvi, sig, rvi)
                self._prev_rvi = rvi
                self._prev_sig = sig

        if baseline is None or not self.atr.initialized:
            return None

        self._base_long_hist.append(baseline < close)
        self._base_short_hist.append(baseline > close)
        self._confirm_long_hist.append(confirm_long)
        self._confirm_short_hist.append(confirm_short)
        self._volume_long_hist.append(volume_long)
        self._volume_short_hist.append(volume_short)
        base_confirm_long = pair_window(self._base_long_hist, self._confirm_long_hist)
        base_confirm_short = pair_window(self._base_short_hist, self._confirm_short_hist)
        self._base_confirm_long_hist.append(base_confirm_long)
        self._base_confirm_short_hist.append(base_confirm_short)
        enter_long = pair_window(self._base_confirm_long_hist, self._volume_long_hist)
        enter_short = pair_window(self._base_confirm_short_hist, self._volume_short_hist)
        flip_short = (
            self._base_short_hist[-1]
            or self._confirm_short_hist[-1]
            or (len(self._base_short_hist) > 1 and self._base_short_hist[-2])
            or (len(self._confirm_short_hist) > 1 and self._confirm_short_hist[-2])
        )
        flip_long = (
            self._base_long_hist[-1]
            or self._confirm_long_hist[-1]
            or (len(self._base_long_hist) > 1 and self._base_long_hist[-2])
            or (len(self._confirm_long_hist) > 1 and self._confirm_long_hist[-2])
        )
        atr_val = float(self.atr.value)
        return {
            "enter_long": enter_long,
            "enter_short": enter_short,
            "exit_long": exit_long or flip_short,
            "exit_short": exit_short or flip_long,
            "atr_check": abs(baseline - close) <= atr_val,
            "atr": atr_val,
        }

    def _stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Source ATR stop; a position without recorded levels (e.g. after restart) fails closed."""
        if self._stop_price <= 0.0:
            return True
        if long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _take_profit_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._take_profit_price <= 0.0:
            return False
        if long:
            return high >= self._take_profit_price
        return low <= self._take_profit_price

    def _open(self, side: OrderSide, price: float, atr: float, *, deferred: bool) -> None:
        instrument_id = self.config.instrument_id
        if deferred and not (self.portfolio.is_flat(instrument_id) and not self._has_pending()):
            # A close is in flight: open only once flat with nothing pending.
            self._deferred_entry = (side, price, atr)
        else:
            self._enter(side, price, atr)

    def on_position_closed(self, event) -> None:
        """Open a deferred entry only once flat with nothing pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or not self.portfolio.is_flat(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._enter(side, price, atr)

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _enter(self, side: OrderSide, price: float, atr: float) -> None:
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
        sl = atr * float(self.config.sl_multiplier)
        tp = atr * float(self.config.tp_multiplier)
        if side == OrderSide.BUY:
            self._stop_price = price - sl
            self._take_profit_price = price + tp
        else:
            self._stop_price = price + sl
            self._take_profit_price = price - tp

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
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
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
        self.atr.reset()
        self.sma_high.reset()
        self.sma_low.reset()
        self._closes.clear()
        self._hull_raw.clear()
        self._hlv = 0
        self._prev_ssl_up = 0.0
        self._prev_ssl_down = 0.0
        self._mma.reset()
        self._smma.reset()
        self._prev_mma = None
        self._prev_smma = None
        self._tdf_hist.clear()
        self._co.clear()
        self._hl.clear()
        self._swma_co_out.clear()
        self._swma_hl_out.clear()
        self._rvi_hist.clear()
        self._prev_rvi = None
        self._prev_sig = None
        self._base_long_hist.clear()
        self._base_short_hist.clear()
        self._confirm_long_hist.clear()
        self._confirm_short_hist.clear()
        self._volume_long_hist.clear()
        self._volume_short_hist.clear()
        self._base_confirm_long_hist.clear()
        self._base_confirm_short_hist.clear()
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
