from __future__ import annotations

from collections import deque
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from statistics import pstdev

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ts-decomp-vwbb-trend"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _HistoricNormalize:
    def __init__(self) -> None:
        self._historic_min = 1.0e10
        self._historic_max = -1.0e10

    def normalize(self, src: float, out_min: float, out_max: float) -> float:
        self._historic_min = min(src, self._historic_min)
        self._historic_max = max(src, self._historic_max)
        span = max(self._historic_max - self._historic_min, 1.0e-10)
        return out_min + (out_max - out_min) * (src - self._historic_min) / span

    def reset(self) -> None:
        self._historic_min = 1.0e10
        self._historic_max = -1.0e10


class _HpFilter:
    """Hodrick-Prescott trend extraction (Pine leng=100, lambda=1000)."""

    def __init__(self, length: int, lam: float) -> None:
        self.length = length
        self.lam = lam
        self._closes: deque[float] = deque(maxlen=length)

    def update(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) < self.length:
            return None
        leng = self.length
        ll1 = leng - 1
        ll2 = leng - 2
        a = [self.lam * (-4.0)] * leng
        b = list(self._closes)
        c = [self.lam * (-4.0)] * leng
        d = [self.lam * 6.0 + 1.0] * leng
        e = [self.lam] * leng
        f = [self.lam] * leng
        d[0] = self.lam + 1.0
        d[ll1] = self.lam + 1.0
        d[1] = self.lam * 5.0 + 1.0
        d[ll2] = self.lam * 5.0 + 1.0
        c[0] = self.lam * (-2.0)
        c[ll2] = self.lam * (-2.0)
        a[0] = self.lam * (-2.0)
        a[ll2] = self.lam * (-2.0)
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
        return x[0]

    def reset(self) -> None:
        self._closes.clear()


class TsDecompVwbbTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hp_lambda: PositiveFloat = 1000.0
    hp_length: PositiveInt = 100
    delta_bb_length: PositiveInt = 20
    delta_bb_mult: PositiveFloat = 2.0
    price_bb_length: PositiveInt = 20
    price_bb_mult: PositiveFloat = 2.0
    donchian_period: PositiveInt = 16
    warmup_days: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TsDecompVwbbTrend(Strategy):
    """HP trend + volume VWAP + dual BB%B delta trend follower.

    FMZ index 3457 (Trend-Following-Strategy-Based-on-Time-Series-Decomposition-and-Volume-Weighted-Bollinger-Bands.md).
    Ports Pine ``BBPBΔ(OBV-PVT)BB`` entry/exit booleans on ``period: 1h``. Pine session VWAP
    resets on ``input.resolution '1'`` (1-minute); port resets VWAP at UTC day boundary on
    hourly bars.     Plot-only SL/TP percent inputs are omitted (not wired in Pine exits).
    Review 2026-08-14: delta BB basis uses EMA(nresult, length) not SMA; long/short
    entries are independent if-blocks (Pine short may follow long same bar).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). One
    entry per bar: when long and short entries fire together the later Pine short entry
    wins unless a short is already held. Exits and flips close reduce-only first; a new
    side opens only in ``on_position_closed`` once the account is flat with no pending
    orders. The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry, then
    latches until flat with nothing pending.
    """

    def __init__(self, config: TsDecompVwbbTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._norm = _HistoricNormalize()
        self._hp = _HpFilter(int(config.hp_length), float(config.hp_lambda))
        self._obv = 0.0
        self._pvt = 0.0
        self._prev_close: float | None = None
        self._prev_combined: float | None = None
        self._nresult_ema: float | None = None
        self._delta_bb_basis_ema: float | None = None
        self._nresult_hist: deque[float] = deque(maxlen=int(config.delta_bb_length))
        self._price_closes: deque[float] = deque(maxlen=int(config.price_bb_length))
        self._hl2_hist: deque[float] = deque(maxlen=int(config.donchian_period) + 1)
        self._low10_hist: deque[float] = deque(maxlen=11)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_open: float | None = None
        self._prev_o5: float | None = None
        self._prev_deltabbr: float | None = None
        self._prev_av: float | None = None
        self._session_date: date | None = None
        self._vwapsum = 0.0
        self._volumesum = 0.0
        self._v2sum = 0.0
        self._av = 0.0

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
        signals = self._signals(bar)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        held_long = is_long and not exiting
        held_short = is_short and not exiting
        side = None
        if signals["short"] and not held_short:
            side = OrderSide.SELL
        elif signals["long"] and not held_long:
            side = OrderSide.BUY
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        signals = self._advance(bar, trade=True)
        if signals is None:
            return None
        long_sig, sell_sig, short_sig, buy_sig, cancel = signals
        return {"long": long_sig, "short": short_sig,
                "exit_long": sell_sig or cancel, "exit_short": buy_sig}

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        volume = bar.volume.as_double()
        hl2 = (high + low) / 2.0

        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_open = self._prev_open
        prev_o5 = self._prev_o5
        prev_deltabbr = self._prev_deltabbr
        prev_av = self._prev_av

        icreturn = (
            prev_high is not None
            and prev_low is not None
            and high < prev_high
            and low > prev_low
        )

        if self._prev_close is not None:
            chg = close - self._prev_close
            if chg > 0:
                self._obv += volume
            elif chg < 0:
                self._obv -= volume
            if self._prev_close != 0.0:
                self._pvt += (chg / self._prev_close) * volume
        self._prev_close = close

        combined = self._obv - self._pvt
        if self._prev_combined is not None:
            result_delta = combined - self._prev_combined
        else:
            result_delta = 0.0
        self._prev_combined = combined

        nresult = _ema_next(
            self._nresult_ema,
            self._norm.normalize(result_delta, -1.0, 1.0),
            20,
        )
        self._nresult_ema = nresult
        self._delta_bb_basis_ema = _ema_next(
            self._delta_bb_basis_ema,
            nresult,
            int(self.config.delta_bb_length),
        )
        self._nresult_hist.append(nresult)
        bbr = None
        if (
            self._delta_bb_basis_ema is not None
            and len(self._nresult_hist) >= int(self.config.delta_bb_length)
        ):
            basis = self._delta_bb_basis_ema
            dev = float(self.config.delta_bb_mult) * pstdev(self._nresult_hist)
            upper = basis + dev
            lower = basis - dev
            if upper != lower:
                bbr = (nresult - lower) / (upper - lower)

        self._price_closes.append(close)
        bbr1 = None
        if len(self._price_closes) >= int(self.config.price_bb_length):
            basis1 = sum(self._price_closes) / len(self._price_closes)
            dev1 = float(self.config.price_bb_mult) * pstdev(self._price_closes)
            upper1 = basis1 + dev1
            lower1 = basis1 - dev1
            if upper1 != lower1:
                bbr1 = (close - lower1) / (upper1 - lower1)

        o5 = self._hp.update(close)
        if o5 is not None:
            bar_date = datetime.fromtimestamp(
                bar.ts_event / 1_000_000_000,
                tz=timezone.utc,
            ).date()
            if self._session_date != bar_date:
                self._session_date = bar_date
                self._vwapsum = o5 * volume
                self._volumesum = volume
                self._v2sum = volume * o5 * o5
            else:
                self._vwapsum += o5 * volume
                self._volumesum += volume
                self._v2sum += volume * o5 * o5
            if self._volumesum > 0.0:
                self._av = self._vwapsum / self._volumesum

        self._hl2_hist.append(hl2)
        self._low10_hist.append(low)
        hi = None
        lo = None
        if len(self._hl2_hist) >= int(self.config.donchian_period) + 1:
            window = list(self._hl2_hist)[:-1]
            hi = max(window[-int(self.config.donchian_period) :])
            lo = min(window[-int(self.config.donchian_period) :])
        up = hi is not None and high > hi
        dn = lo is not None and low < lo

        lowerbbh = None
        if len(self._low10_hist) >= 11:
            lowerbbh = min(list(self._low10_hist)[-11:-1])
        bbh = False
        if (
            lowerbbh is not None
            and prev_high is not None
            and prev_low is not None
            and low == open_
            and open_ < lowerbbh
            and open_ < close
        ):
            bbh = close > ((prev_high - prev_low) / 2.0) + prev_low

        if bbr is None or bbr1 is None or o5 is None or self._av <= 0.0:
            self._stash_bar(bar, o5, bbr, bbr1)
            return None

        deltabbr = bbr1 - bbr
        long5 = close < self._av and (
            prev_av is not None and self._av > prev_av
        )
        sell5 = close > self._av
        z5 = bbr1 < 0.0
        a5 = bbr < 0.0
        z1 = bbr1 >= 1.0
        z2 = 0.7 <= bbr1 < 1.0
        a1 = bbr >= 1.0
        l20 = (
            prev_deltabbr is not None
            and _crossed_over(prev_deltabbr, 0.0, deltabbr, 0.0)
        )
        l40 = prev_o5 is not None and _crossed_over(prev_o5, 0.0, o5, 0.0)
        c1 = o5 >= 1.0
        b1 = deltabbr >= 1.0
        cancel = open_ >= prev_high if prev_high is not None else False

        long_sig = (long5 or z5 or a5) and (icreturn or bbh or up)
        sell_sig = ((z1 or a1) or (l40 and l20)) and (icreturn or dn) and (c1 or b1)
        short_sig = ((z1 or z2 or a1 or sell5) and (l40 or l20)) and icreturn
        buy_sig = (z5 or (0.0 <= bbr1 < 0.3) or a5 or long5) and (icreturn or dn)

        self._stash_bar(bar, o5, bbr, bbr1)
        if not trade:
            return None
        return long_sig, sell_sig, short_sig, buy_sig, cancel

    def _stash_bar(
        self,
        bar: Bar,
        o5: float | None,
        bbr: float | None,
        bbr1: float | None,
    ) -> None:
        self._prev_high = bar.high.as_double()
        self._prev_low = bar.low.as_double()
        self._prev_open = bar.open.as_double()
        if o5 is not None:
            self._prev_o5 = o5
        if bbr is not None and bbr1 is not None:
            self._prev_deltabbr = bbr1 - bbr
        if self._av > 0.0:
            self._prev_av = self._av

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._norm.reset()
        self._hp.reset()
        self._obv = 0.0
        self._pvt = 0.0
        self._prev_close = None
        self._prev_combined = None
        self._nresult_ema = None
        self._delta_bb_basis_ema = None
        self._nresult_hist.clear()
        self._price_closes.clear()
        self._hl2_hist.clear()
        self._low10_hist.clear()
        self._prev_high = None
        self._prev_low = None
        self._prev_open = None
        self._prev_o5 = None
        self._prev_deltabbr = None
        self._prev_av = None
        self._session_date = None
        self._vwapsum = 0.0
        self._volumesum = 0.0
        self._v2sum = 0.0
        self._av = 0.0
        self._exit_pending = False
        self._deferred_entry = None
