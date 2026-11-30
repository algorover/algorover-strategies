from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log, sqrt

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

STRATEGY_SLUG = "momentum-trend-vfi-tsi-cover"
MIN_STOP_LOSS_PCT = 0.1


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


class _LazyBearVfi:
    def __init__(self, length: int, coef: float, vcoef: float, zima_period: int) -> None:
        self._length = length
        self._coef = coef
        self._vcoef = vcoef
        self._zima_period = zima_period
        self._inter: deque[float] = deque(maxlen=30)
        self._vcp_hist: deque[float] = deque(maxlen=length)
        self._vol_hist: deque[float] = deque(maxlen=length + 1)
        self._prev_typical: float | None = None
        self.vfi = 0.0
        self.vfima = 0.0
        self.vfima_s = 0.0
        self.zima = 0.0
        self._vfima_hist: deque[float] = deque(maxlen=25)
        self._ema_vfi: float | None = None
        self._ema_vfima: float | None = None
        self.initialized = False

    def update(self, high: float, low: float, close: float, volume: float) -> None:
        typical = (high + low + close) / 3.0
        self._vol_hist.append(volume)
        if self._prev_typical is not None and self._prev_typical > 0.0 and typical > 0.0:
            self._inter.append(log(typical) - log(self._prev_typical))
        mf = 0.0 if self._prev_typical is None else typical - self._prev_typical
        self._prev_typical = typical
        if len(self._inter) < 30 or len(self._vol_hist) < self._length + 1:
            return
        mean_inter = sum(self._inter) / len(self._inter)
        vinter = sqrt(sum((x - mean_inter) ** 2 for x in self._inter) / 30)
        cutoff = self._coef * vinter * close
        vave = sum(list(self._vol_hist)[-self._length - 1 : -1]) / self._length
        if vave <= 0.0:
            return
        vmax = vave * self._vcoef
        vc = min(volume, vmax)
        vcp = vc if mf > cutoff else (-vc if mf < -cutoff else 0.0)
        self._vcp_hist.append(vcp)
        if len(self._vcp_hist) < self._length:
            return
        self.vfi = sum(self._vcp_hist) / vave
        self._ema_vfi = _ema_next(self._ema_vfi, self.vfi, 25)
        self.vfima = self._ema_vfi
        self._vfima_hist.append(self.vfima)
        if len(self._vfima_hist) >= 25:
            self.vfima_s = sum(self._vfima_hist) / 25
        self._ema_vfima = _ema_next(self._ema_vfima, self.vfima, self._zima_period)
        self.zima = self._ema_vfima if self._ema_vfima is not None else self.vfima
        if len(self._vfima_hist) >= 25 and self._ema_vfima is not None:
            self.initialized = True


class _Tsi:
    def __init__(self, long_len: int, short_len: int) -> None:
        self._long = long_len
        self._short = short_len
        self._prev_price: float | None = None
        self._ema_pc_long: float | None = None
        self._ema_pc_short: float | None = None
        self._ema_abs_long: float | None = None
        self._ema_abs_short: float | None = None
        self.value = 0.0
        self.initialized = False

    def update(self, price: float) -> None:
        if self._prev_price is None:
            self._prev_price = price
            return
        pc = price - self._prev_price
        self._prev_price = price
        self._ema_pc_long = _ema_next(self._ema_pc_long, pc, self._long)
        self._ema_pc_short = _ema_next(self._ema_pc_short, self._ema_pc_long or pc, self._short)
        self._ema_abs_long = _ema_next(self._ema_abs_long, abs(pc), self._long)
        self._ema_abs_short = _ema_next(
            self._ema_abs_short,
            self._ema_abs_long or abs(pc),
            self._short,
        )
        if self._ema_pc_short is None or self._ema_abs_short is None or self._ema_abs_short == 0.0:
            return
        self.value = 60.0 * (self._ema_pc_short / self._ema_abs_short)
        self.initialized = True


class MomentumTrendVfiTsiCoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vfi_length: PositiveInt = 130
    zima_length: PositiveInt = 100
    clearance_min: PositiveFloat = 5.0
    zima_floor: PositiveFloat = 6.0
    profit_take_usd: PositiveFloat = 750.0
    t2_min: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 200
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class MomentumTrendVfiTsiCover(Strategy):
    """Multi-indicator momentum short with VFI/TSI cover and profit take.

    FMZ index 4119 (多种技术指标动量趋向策略Momentum-Trend-Strategy.md).
    Pine short on VFI zima vs T3 stack; ``Zcover`` long when T3>zima and rising zima;
    ``ProfitTake`` long when open profit exceeds 750 USD. Netting short-biased cover logic.
    No backtest period header; chart assumed ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. Any reversal (short -> cover
    long, long -> short) closes the open position reduce-only first and opens the
    new side only after ``on_position_closed`` proves the account flat with no
    pending orders. The source has no loss exit for either side; a percent stop
    from the actual average entry (``stop_loss_pct``) is checked on completed bars
    and latches until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, percent stop and exit latch.
    """

    def __init__(self, config: MomentumTrendVfiTsiCoverConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast12: float | None = None
        self._ema_slow26: float | None = None
        self._macd_hist: deque[float] = deque(maxlen=9)
        self._msignal = 0.0
        self._prev_msignal = 0.0
        self._vrsi = _WilderRsi(50)
        self._vfi = _LazyBearVfi(
            int(config.vfi_length),
            0.2,
            2.5,
            int(config.zima_length),
        )
        self._tsi = _Tsi(24, 7)
        self._trend_hist: deque[float] = deque(maxlen=5)
        self._t2 = 0.0
        self._t3 = 0.0
        self._prev_zima = 0.0
        self._prev_t3 = 0.0
        self._prev_t2 = 0.0
        self._ema_t2: float | None = None
        self._ema_t3: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()

        if is_short and (signals["cover"] or signals["profit"]):
            # Source covers the short, then re-shorts on a short signal or goes long.
            side = OrderSide.SELL if signals["short"] else OrderSide.BUY
            self._stage(side, close, opposite_open=True)
            return
        if signals["short"] and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)
        elif (signals["cover"] or signals["profit"]) and not is_long and not is_short:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        vol = bar.volume.as_double()
        price = (o + h + l + c) / 4.0

        self._ema_fast12 = _ema_next(self._ema_fast12, c, 12)
        self._ema_slow26 = _ema_next(self._ema_slow26, c, 26)
        if self._ema_fast12 is None or self._ema_slow26 is None:
            return None
        macd = self._ema_fast12 - self._ema_slow26
        self._macd_hist.append(macd)
        if len(self._macd_hist) == 9:
            self._prev_msignal = self._msignal
            self._msignal = sum(self._macd_hist) / 9.0 * 40.0

        self._vrsi.update(price)
        self._vfi.update(h, l, c, vol)
        self._tsi.update(price)

        if not (
            self._vrsi.initialized
            and self._vfi.initialized
            and self._tsi.initialized
            and len(self._macd_hist) == 9
        ):
            return None

        trend_signal = (self._tsi.value + self._msignal + self._vfi.vfi) / 3.0 * 1.75
        self._trend_hist.append(trend_signal)
        t1 = sum(self._trend_hist) / len(self._trend_hist) if self._trend_hist else trend_signal
        self._prev_t2 = self._t2
        self._ema_t2 = _ema_next(self._ema_t2, trend_signal, 25)
        self._t2 = self._ema_t2 if self._ema_t2 is not None else trend_signal
        self._prev_t3 = self._t3
        self._ema_t3 = _ema_next(self._ema_t3, self._t2, 25)
        self._t3 = self._ema_t3 if self._ema_t3 is not None else self._t2

        zima = self._vfi.zima
        vfima_s = self._vfi.vfima_s
        vfima = self._vfi.vfima
        clearance = abs(zima - self._msignal)
        prev_zima = self._prev_zima
        prev_t3 = self._prev_t3
        prev_t2 = self._prev_t2
        self._prev_zima = zima

        if not trade:
            return None

        short_sig = (
            zima > self._t3
            and clearance > float(self.config.clearance_min)
            and zima < prev_zima
            and zima > vfima_s
            and zima > vfima
            and self._t3 < prev_t3
            and zima > float(self.config.zima_floor)
        )
        cover_sig = self._t3 > zima and zima > prev_zima
        open_profit = 0.0
        if hasattr(self, "portfolio") and self.portfolio is not None and hasattr(
            self.portfolio, "unrealized_pnl",
        ):
            unrealized = self.portfolio.unrealized_pnl(self.config.instrument_id)
            if unrealized is not None:
                open_profit = unrealized.as_double()
        profit_sig = (
            open_profit > float(self.config.profit_take_usd)
            and self._t2 > prev_t2
            and self._t2 > float(self.config.t2_min)
        )
        return {"short": short_sig, "cover": cover_sig, "profit": profit_sig}

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        self._ema_fast12 = None
        self._ema_slow26 = None
        self._macd_hist.clear()
        self._msignal = 0.0
        self._prev_msignal = 0.0
        self._vrsi = _WilderRsi(50)
        self._vfi = _LazyBearVfi(
            int(self.config.vfi_length),
            0.2,
            2.5,
            int(self.config.zima_length),
        )
        self._tsi = _Tsi(24, 7)
        self._trend_hist.clear()
        self._t2 = 0.0
        self._t3 = 0.0
        self._prev_zima = 0.0
        self._prev_t3 = 0.0
        self._prev_t2 = 0.0
        self._ema_t2 = None
        self._ema_t3 = None
        self._exit_pending = False
        self._deferred_entry = None
