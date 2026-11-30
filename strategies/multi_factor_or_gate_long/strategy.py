from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log
from statistics import pstdev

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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-factor-or-gate-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.value: float | None = None
        self.prev_value: float | None = None
        self.ep: float | None = None
        self.af = start
        self.rising: bool | None = None

    def update(self, high: float, low: float) -> None:
        self.prev_value = self.value
        if self.value is None:
            self.rising = True
            self.value = low
            self.ep = high
            self.af = self.start
            return
        assert self.rising is not None and self.ep is not None
        prev = self.value
        if self.rising:
            self.value = min(prev + self.af * (self.ep - prev), low)
            if high > self.ep:
                self.ep = high
                self.af = min(self.af + self.increment, self.maximum)
            if low < prev:
                self.rising = False
                self.value = self.ep
                self.ep = low
                self.af = self.start
        else:
            self.value = max(prev + self.af * (self.ep - prev), high)
            if low < self.ep:
                self.ep = low
                self.af = min(self.af + self.increment, self.maximum)
            if high > prev:
                self.rising = True
                self.value = self.ep
                self.ep = high
                self.af = self.start


class _LeledcMajor:
    def __init__(self, qual: int, length: int) -> None:
        self.qual = qual
        self.length = length
        self._closes: deque[float] = deque(maxlen=5)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self.bindex = 0
        self.sindex = 0
        self.signal = 0

    def update(self, *, open_price: float, high: float, low: float, close: float) -> int:
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self.signal = 0
        if len(self._closes) < 5:
            return 0
        if close > self._closes[-5]:
            self.bindex += 1
        if close < self._closes[-5]:
            self.sindex += 1
        if (
            self.bindex > self.qual
            and close < open_price
            and len(self._highs) == self.length
            and high >= max(self._highs)
        ):
            self.bindex = 0
            self.signal = -1
        if (
            self.sindex > self.qual
            and close > open_price
            and len(self._lows) == self.length
            and low <= min(self._lows)
        ):
            self.sindex = 0
            self.signal = 1
        return self.signal


class _AmaWave:
    def __init__(self, length: int = 20, filter_pct: float = 10.0) -> None:
        self.length = length
        self.filter_pct = filter_pct
        self._closes: deque[float] = deque(maxlen=length + 1)
        self.ama: float | None = None
        self.amalow: float | None = None
        self.amahigh: float | None = None
        self.bw = 0
        self.prev_bw = 0

    def update(self, close: float) -> tuple[bool, bool]:
        self._closes.append(close)
        long_entry = short_entry = False
        if len(self._closes) < self.length + 1:
            return long_entry, short_entry
        src = close
        noise = sum(abs(self._closes[i] - self._closes[i - 1]) for i in range(1, len(self._closes)))
        s = abs(self._closes[-1] - self._closes[0])
        efratio = s / noise if noise != 0.0 else 0.0
        smooth = pow(efratio * 0.6022 + 0.0645, 2)
        prev_ama = self.ama if self.ama is not None else close
        self.ama = prev_ama + smooth * (src - prev_ama)
        ama_series = [self.ama]
        if len(self._closes) >= self.length:
            diffs = [self.ama - prev_ama]
            filt = self.filter_pct / 100.0 * (pstdev(diffs) if len(diffs) > 1 else 0.0)
        else:
            filt = 0.0
        if self.ama < prev_ama:
            self.amalow = self.ama
        else:
            self.amalow = self.amalow if self.amalow is not None else self.ama
        if self.ama > prev_ama:
            self.amahigh = self.ama
        else:
            self.amahigh = self.amahigh if self.amahigh is not None else self.ama
        self.prev_bw = self.bw
        if self.amalow is not None and (self.ama - self.amalow) > filt:
            self.bw = 1
        elif self.amahigh is not None and (self.amahigh - self.ama) > filt:
            self.bw = -1
        else:
            self.bw = 0
        long_entry = self.bw == 1 and self.prev_bw != 1
        short_entry = self.bw == -1 and self.prev_bw != -1
        return long_entry, short_entry


class _Rmo:
    def __init__(self) -> None:
        self._prev_close: float | None = None
        self._prev_mas: list[float | None] = [None] * 9
        self._closes: deque[float] = deque(maxlen=10)
        self._swing2: float | None = None
        self._prev_swing2: float | None = None
        self._swing3: float | None = None
        self._prev_swing3: float | None = None
        self._rmo: float | None = None
        self._prev_ribbon: int | None = None
        self._ribbon = 0

    @staticmethod
    def _sma2(current: float, previous: float | None) -> float:
        if previous is None:
            return current
        return (current + previous) / 2.0

    @staticmethod
    def _ema(current: float, previous: float | None, period: int) -> float:
        if previous is None:
            return current
        alpha = 2.0 / (period + 1.0)
        return alpha * current + (1.0 - alpha) * previous

    def update(self, close: float, high: float, low: float) -> tuple[bool, bool]:
        long_entry = short_entry = False
        ma1 = self._sma2(close, self._prev_close)
        ma2 = self._sma2(ma1, self._prev_mas[0])
        ma3 = self._sma2(ma2, self._prev_mas[1])
        ma4 = self._sma2(ma3, self._prev_mas[2])
        ma5 = self._sma2(ma4, self._prev_mas[3])
        ma6 = self._sma2(ma5, self._prev_mas[4])
        ma7 = self._sma2(ma6, self._prev_mas[5])
        ma8 = self._sma2(ma7, self._prev_mas[6])
        ma9 = self._sma2(ma8, self._prev_mas[7])
        ma10 = self._sma2(ma9, self._prev_mas[8])
        self._prev_close = close
        self._prev_mas = [ma1, ma2, ma3, ma4, ma5, ma6, ma7, ma8, ma9]

        self._closes.append(close)
        if len(self._closes) < 10:
            return long_entry, short_entry
        hi = max(self._closes)
        lo = min(self._closes)
        ma_avg = (ma1 + ma2 + ma3 + ma4 + ma5 + ma6 + ma7 + ma8 + ma9 + ma10) / 10.0
        swing1 = 100.0 * (close - ma_avg) / (hi - lo) if hi != lo else 0.0

        self._prev_swing2 = self._swing2
        self._prev_swing3 = self._swing3
        swing2 = self._ema(swing1, self._swing2, 30)
        swing3 = self._ema(swing2, self._swing3, 30)
        rmo = self._ema(swing1, self._rmo, 81)
        self._swing2 = swing2
        self._swing3 = swing3
        self._rmo = rmo
        if self._prev_swing2 is None or self._prev_swing3 is None:
            self._prev_ribbon = self._ribbon = 1 if rmo > 0.0 else (-1 if rmo < 0.0 else 0)
            return long_entry, short_entry
        bull_trend = rmo > 0.0
        bear_trend = rmo < 0.0
        prev_ribbon = self._prev_ribbon
        self._ribbon = 1 if bull_trend else (-1 if bear_trend else 0)
        impulse_up = swing2 > 0.0
        impulse_down = rmo < 0.0
        bar_kol = 1 if impulse_up else (-1 if impulse_down else (1 if bull_trend else 0))
        if (
            prev_ribbon is not None
            and self._prev_swing2 is not None
            and self._prev_swing3 is not None
            and self._swing2 is not None
            and self._swing3 is not None
        ):
            crossed_up = self._prev_swing2 <= self._prev_swing3 and swing2 > swing3
            crossed_down = self._prev_swing2 >= self._prev_swing3 and swing2 < swing3
            long_entry = (
                self._ribbon == 1
                and prev_ribbon != 1
                and prev_ribbon == -1
                and bar_kol == 1
                and crossed_up
            )
            short_entry = (
                self._ribbon == -1
                and prev_ribbon != -1
                and prev_ribbon == 1
                and bar_kol == -1
                and crossed_down
            )
        self._prev_ribbon = self._ribbon
        return long_entry, short_entry


class _Vfi:
    def __init__(self, length: int = 130, coef: float = 0.2, vcoef: float = 2.5) -> None:
        self.length = length
        self.coef = coef
        self.vcoef = vcoef
        self._typical_logs: deque[float] = deque(maxlen=31)
        self._typical_prev: float | None = None
        self._volume_sma: deque[float] = deque(maxlen=length)
        self._vcp_sum: deque[float] = deque(maxlen=length)
        self._vfi_history: deque[float] = deque(maxlen=3)
        self.vfi = 0.0
        self.prev_vfi = 0.0

    def update(self, *, high: float, low: float, close: float, volume: float) -> tuple[bool, bool]:
        typical = (high + low + close) / 3.0
        bullish = bearish = False
        prev_typical = self._typical_prev
        if prev_typical is not None:
            self._typical_logs.append(log(typical) - log(prev_typical))
        mf = typical - prev_typical if prev_typical is not None else 0.0
        self._typical_prev = typical
        self._volume_sma.append(volume)
        if len(self._typical_logs) < 30 or len(self._volume_sma) < self.length:
            return bullish, bearish
        vinter = pstdev(list(self._typical_logs))
        cutoff = self.coef * vinter * close
        vave = sum(list(self._volume_sma)[:-1]) / (self.length - 1)
        vmax = vave * self.vcoef
        vc = volume if volume < vmax else vmax
        if mf > cutoff:
            vcp = vc
        elif mf < -cutoff:
            vcp = -vc
        else:
            vcp = 0.0
        self._vcp_sum.append(vcp)
        if len(self._vcp_sum) < self.length:
            return bullish, bearish
        raw_vfi = sum(self._vcp_sum) / vave if vave != 0.0 else 0.0
        self._vfi_history.append(raw_vfi)
        self.prev_vfi = self.vfi
        self.vfi = sum(self._vfi_history) / len(self._vfi_history)
        bullish = self.vfi > 0.0 and self.prev_vfi <= 0.0
        bearish = self.vfi < 0.0 and self.prev_vfi >= 0.0
        return bullish, bearish


class MultiFactorOrGateLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_period: PositiveInt = 20
    kijun_period: PositiveInt = 60
    chikou_period: PositiveInt = 120
    displacement: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiFactorOrGateLong(Strategy):
    """Multi-indicator OR-gate long with bearish OR close.

    FMZ index 3741 (Multi-factor-Quantitative-Trading-Strategy.md). Pine long on
    any of Leledc major, PSAR flip, Ichimoku strong bull, AMA wave, RMO, or VFI;
    close long on bearish OR of the same set. Short entry block is commented out
    in source. No chart period in Pine header; uses ``1-HOUR-LAST-EXTERNAL``.

    2026-08-17 review: fix RMO cm2 SMA(2) stack and SwingTrd3 EMA(30) chain.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The source has no loss
    exit, so a ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``) is
    checked on every completed bar; it cancels open orders and closes reduce-only,
    latching until actually flat with nothing pending. A net position without a
    strategy position record, or an unexpected short, is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop and
    exit latch.
    """

    def __init__(self, config: MultiFactorOrGateLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._leledc = _LeledcMajor(6, 30)
        self._psar = _ParabolicSar(0.02, 0.02, 0.2)
        self._tenkan = _DonchianMid(int(config.tenkan_period))
        self._kijun = _DonchianMid(int(config.kijun_period))
        self._senkou_b = _DonchianMid(int(config.chikou_period))
        self._senkou_a_history: deque[float] = deque(maxlen=int(config.displacement) + 1)
        self._senkou_b_history: deque[float] = deque(maxlen=int(config.displacement) + 1)
        self._prev_tenkan: float | None = None
        self._prev_kijun: float | None = None
        self._ama = _AmaWave()
        self._rmo = _Rmo()
        self._vfi = _Vfi()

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
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short is closed rather than held.
        risk_exit = is_short or (is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        ))
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        long_cond, close_long = signals
        close = bar.close.as_double()
        if long_cond:
            if not is_long:
                self._enter(close)
        elif close_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        lele_sig = self._leledc.update(open_price=open_price, high=high, low=low, close=close)
        lele_bull = lele_sig == 1
        lele_bear = lele_sig == -1

        self._psar.update(high, low)
        psar = self._psar.value
        prev_psar = self._psar.prev_value
        psar_bull = psar is not None and prev_psar is not None and psar < high and prev_psar > low
        psar_bear = psar is not None and prev_psar is not None and psar > low and prev_psar < high

        self._tenkan.update(high, low)
        self._kijun.update(high, low)
        self._senkou_b.update(high, low)
        if not (self._tenkan.initialized and self._kijun.initialized and self._senkou_b.initialized):
            return None
        tenkan = self._tenkan.value
        kijun = self._kijun.value
        assert tenkan is not None and kijun is not None
        senkou_a = (tenkan + kijun) / 2.0
        senkou_b = self._senkou_b.value
        assert senkou_b is not None
        self._senkou_a_history.append(senkou_a)
        self._senkou_b_history.append(senkou_b)
        disp = int(self.config.displacement)
        if len(self._senkou_a_history) <= disp or len(self._senkou_b_history) <= disp:
            return None
        displaced_a = self._senkou_a_history[-disp - 1]
        displaced_b = self._senkou_b_history[-disp - 1]
        prev_tenkan = self._prev_tenkan
        prev_kijun = self._prev_kijun
        ich_bull = ich_bear = False
        if prev_tenkan is not None and prev_kijun is not None:
            crossed_up = _crossed_over(prev_tenkan, prev_kijun, tenkan, kijun)
            crossed_down = _crossed_under(prev_tenkan, prev_kijun, tenkan, kijun)
            ich_bull = (
                crossed_up
                and tenkan > displaced_a
                and tenkan > displaced_b
                and low > tenkan
                and displaced_a > displaced_b
            )
            ich_bear = (
                crossed_down
                and tenkan < displaced_a
                and tenkan < displaced_b
                and high < tenkan
                and displaced_a < displaced_b
            )
        self._prev_tenkan = tenkan
        self._prev_kijun = kijun

        ama_long, ama_short = self._ama.update(close)
        rmo_long, rmo_short = self._rmo.update(close, high, low)
        vfi_long, vfi_short = self._vfi.update(high=high, low=low, close=close, volume=volume)

        long_cond = lele_bull or psar_bull or ich_bull or ama_long or rmo_long or vfi_long
        close_long = lele_bear or psar_bear or ich_bear or ama_short or rmo_short or vfi_short
        if not trade:
            return None
        return long_cond, close_long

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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """stop_loss_pct from the actual average fill; missing record means exit."""
        entry = self._strategy_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _qty(self, price: float):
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

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._senkou_a_history.clear()
        self._senkou_b_history.clear()
        self._prev_tenkan = None
        self._prev_kijun = None
        self._leledc = _LeledcMajor(6, 30)
        self._psar = _ParabolicSar(0.02, 0.02, 0.2)
        self._tenkan = _DonchianMid(int(self.config.tenkan_period))
        self._kijun = _DonchianMid(int(self.config.kijun_period))
        self._senkou_b = _DonchianMid(int(self.config.chikou_period))
        self._ama = _AmaWave()
        self._rmo = _Rmo()
        self._vfi = _Vfi()
        self._exit_pending = False
