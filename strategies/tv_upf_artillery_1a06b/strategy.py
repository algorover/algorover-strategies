from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def ema_step(prev: float | None, value: float, length: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (length + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def sma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return sum(window) / len(window)


class _Rma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None
        self._seed: list[float] = []

    def update(self, x: float) -> float | None:
        if self.v is None:
            self._seed.append(x)
            if len(self._seed) < self.n:
                return None
            self.v = sum(self._seed) / self.n
            return self.v
        self.v = (self.v * (self.n - 1) + x) / self.n
        return self.v


def dema_step(closes: deque[float], period: int) -> float | None:
    if len(closes) < period:
        return None
    ema1: float | None = None
    ema2: float | None = None
    for c in closes:
        ema1 = ema_step(ema1, c, period)
        ema2 = ema_step(ema2, ema1, period)
    if ema1 is None or ema2 is None:
        return None
    return 2 * ema1 - ema2

STRATEGY_SLUG = "tv-upf-artillery-1a06b"


class _Pivot:
    def __init__(self, left: int, right: int) -> None:
        self.left = left
        self.right = right
        self._hs: deque[float] = deque(maxlen=left + right + 1)
        self._ls: deque[float] = deque(maxlen=left + right + 1)

    def highs(self) -> tuple[bool, float | None]:
        self._hs  # type hint
        return False, None

    def update(self, h: float, l: float) -> tuple[bool, bool, float | None, float | None]:
        self._hs.append(h)
        self._ls.append(l)
        if len(self._hs) < self.left + self.right + 1:
            return False, False, None, None
        hi = list(self._hs)
        lo = list(self._ls)
        piv_h = hi[self.left]
        piv_l = lo[self.left]
        ph = all(piv_h >= x for x in hi[: self.left]) and all(piv_h > x for x in hi[self.left + 1 :])
        pl = all(piv_l <= x for x in lo[: self.left]) and all(piv_l < x for x in lo[self.left + 1 :])
        return ph, pl, piv_h if ph else None, piv_l if pl else None


class UpfArtillery1a06bConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    piv_left: PositiveInt = 3
    piv_right: PositiveInt = 2
    atr_len: PositiveInt = 14
    sd_mult: PositiveFloat = 1.0
    rsi_len: PositiveInt = 14
    rsi_bull: PositiveFloat = 40.0
    rsi_bear: PositiveFloat = 60.0
    vol_len: PositiveInt = 20
    vol_mult: PositiveFloat = 0.8
    sl_mult: PositiveFloat = 1.5
    tp1_mult: PositiveFloat = 1.0
    max_trades_day: PositiveInt = 5
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class UpfArtillery1a06b(Strategy):
    def __init__(self, config: UpfArtillery1a06bConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._piv = _Pivot(int(config.piv_left), int(config.piv_right))
        self._atr = _Rma(int(config.atr_len))
        self._pc_atr: float | None = None
        self._rsi = _Rma(int(config.rsi_len))
        self._rsi_up = _Rma(int(config.rsi_len))
        self._rsi_dn = _Rma(int(config.rsi_len))
        self._rsi_pc: float | None = None
        self._vols: deque[float] = deque(maxlen=int(config.vol_len))
        self._last_ph = self._last_pl = None
        self._day_trades = 0
        self._entry: float | None = None
        self._stop_price: float | None = None
        self._tp1: float | None = None
        self._last_day: int | None = None

    def _atr_v(self, h: float, l: float, c: float) -> float | None:
        tr = h - l if self._pc_atr is None else max(h - l, abs(h - self._pc_atr), abs(l - self._pc_atr))
        self._pc_atr = c
        return self._atr.update(tr)

    def _rsi_v(self, c: float) -> float | None:
        if self._rsi_pc is None:
            self._rsi_pc = c
            return None
        ch = c - self._rsi_pc
        self._rsi_pc = c
        up = self._rsi_up.update(max(ch, 0.0))
        dn = self._rsi_dn.update(max(-ch, 0.0))
        if up is None or dn is None:
            return None
        if dn == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + up / dn)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        v = float(bar.volume.as_double()) if bar.volume else 1.0
        atr = self._atr_v(h, l, c)
        rsi = self._rsi_v(c)
        ph, pl, piv_h, piv_l = self._piv.update(h, l)
        self._vols.append(v)
        if atr is None or rsi is None:
            return
        if piv_h is not None:
            self._last_ph = piv_h
        if piv_l is not None:
            self._last_pl = piv_l
        vma = sum(self._vols) / len(self._vols) if self._vols else 0.0
        vol_ok = v >= vma * float(self.config.vol_mult)
        demand_hi = (self._last_pl + atr * float(self.config.sd_mult)) if self._last_pl is not None else None
        supply_lo = (self._last_ph - atr * float(self.config.sd_mult)) if self._last_ph is not None else None
        day_key = int(bar.ts_event // 86_400_000_000_000)
        if self._last_day != day_key:
            self._day_trades = 0
            self._last_day = day_key
        can = self._day_trades < int(self.config.max_trades_day)
        iid = self.config.instrument_id
        long_go = pl and demand_hi is not None and l <= demand_hi and rsi >= float(self.config.rsi_bull) and c > o and vol_ok and can and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid))
        short_go = ph and supply_lo is not None and h >= supply_lo and rsi <= float(self.config.rsi_bear) and c < o and vol_ok and can and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid))
        if long_go:
            self._stop_price = c - atr * float(self.config.sl_mult)
            self._tp1 = c + atr * float(self.config.tp1_mult)
            self._entry = c
            self._open(c, OrderSide.BUY)
            self._day_trades += 1
        elif short_go:
            self._stop_price = c + atr * float(self.config.sl_mult)
            self._tp1 = c - atr * float(self.config.tp1_mult)
            self._entry = c
            self._open(c, OrderSide.SELL)
            self._day_trades += 1
        if self._entry is not None and self._stop_price is not None and self._tp1 is not None:
            if self.portfolio.is_net_long(iid) and (l <= self._stop_price or h >= self._tp1):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._tp1 = None
            elif self.portfolio.is_net_short(iid) and (h >= self._stop_price or l <= self._tp1):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._tp1 = None

    def _open(self, price: float, side: OrderSide) -> None:
        if self.instrument is None:
            return
        try:
            snap = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price
            )
            c = self.config
            d = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snap.current_equity,
                current_gross_exposure=snap.current_gross_exposure,
                reserved_open_order_exposure=snap.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            qty = round_order_quantity(raw_quantity=d.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=float(qty),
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
            emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": d.target_notional,
                "current_equity": snap.current_equity,
                "current_gross_exposure": snap.current_gross_exposure,
                "reserved_open_order_exposure": snap.reserved_open_order_exposure,
                "maximum_notional": d.maximum_notional,
                "quantity": float(qty),
                "actual_notional": minimums.actual_notional,
            },
        )
            self.submit_order(self.order_factory.market(self.config.instrument_id, side, qty))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
