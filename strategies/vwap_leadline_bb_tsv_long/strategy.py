from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "vwap-leadline-bb-tsv-long"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def rolling_vwap(
    highs: deque[float],
    lows: deque[float],
    closes: deque[float],
    volumes: deque[float],
    period: int,
) -> float | None:
    if len(highs) < period:
        return None
    tp_vol = 0.0
    vol_sum = 0.0
    for h, l, c, v in zip(
        list(highs)[-period:],
        list(lows)[-period:],
        list(closes)[-period:],
        list(volumes)[-period:],
        strict=True,
    ):
        typical = (h + l + c) / 3.0
        tp_vol += typical * v
        vol_sum += v
    if vol_sum <= 0.0:
        return None
    return tp_vol / vol_sum


class VwapLeadlineBbTsvLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    slow_tenkan_period: PositiveInt = 9
    slow_kijun_period: PositiveInt = 26
    fast_tenkan_period: PositiveInt = 5
    fast_kijun_period: PositiveInt = 13
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    tsv_length: PositiveInt = 13
    tsv_ema_period: PositiveInt = 7
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.24


class VwapLeadlineBbTsvLong(Strategy):
    """VWAP lead-line trend hunter with Bollinger and TSV confirmation.

    FMZ index 3250 (Trend-Following-Strategy-Based-on-Volume-weighted-Average-
    Price-and-Volatility.md). Long when fast and slow lead-lines rise, TSV is
    positive and above its EMA, and close exceeds the upper Bollinger band.
    Exit when both lead-lines decline. Long-only. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Pine fast Kijun VWAP uses ``typicalPriceKS`` for
    the volume term (kept verbatim). Backtest date inputs omitted.
    V3: ``order_fraction`` of initial capital x leverage under the Runtime exposure
    cap replaces Pine percent-of-equity sizing; an added ``stop_loss_pct`` from the
    actual average fill latches reduce-only closes.
    """

    def __init__(self, config: VwapLeadlineBbTsvLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100.0)")
        max_period = max(
            int(config.slow_tenkan_period),
            int(config.slow_kijun_period),
            int(config.fast_tenkan_period),
            int(config.fast_kijun_period),
            int(config.bb_length),
            int(config.tsv_length),
        )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=max_period + 5)
        self._lows: deque[float] = deque(maxlen=max_period + 5)
        self._closes: deque[float] = deque(maxlen=max_period + 5)
        self._volumes: deque[float] = deque(maxlen=max_period + 5)
        self._slow_tenkan_hist: deque[float] = deque(maxlen=int(config.slow_tenkan_period))
        self._slow_kijun_hist: deque[float] = deque(maxlen=int(config.slow_kijun_period))
        self._fast_tenkan_hist: deque[float] = deque(maxlen=int(config.fast_tenkan_period))
        self._fast_kijun_hist: deque[float] = deque(maxlen=int(config.fast_kijun_period))
        self._bb_lead_hist: deque[float] = deque(maxlen=int(config.bb_length))
        self._tsv_hist: deque[float] = deque(maxlen=int(config.tsv_length))
        self._tsv_ema: float | None = None
        self._prev_fast_lead: float | None = None
        self._prev_slow_lead: float | None = None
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
        if self._guard(bar) or signals is None or self._has_pending():
            return
        entry_sig, exit_sig = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and exit_sig:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif entry_sig and not is_long:
            self._open(OrderSide.BUY, close)

    def _guard(self, bar: Bar) -> bool:
        """V3 exit latch and loss exit; True means the bar is consumed by the exit path."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return True
        if (is_long or is_short) and self._stop_hit(bar, is_long=is_long):
            self._latch_exit(True)
            return True
        return False

    def _lead_line(
        self,
        vwap_hist: deque[float],
        period: int,
    ) -> float | None:
        if len(vwap_hist) < period:
            return None
        window = list(vwap_hist)[-period:]
        tenkan = (min(window) + max(window)) / 2.0
        return tenkan

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_close = self._closes[-1] if self._closes else None
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._volumes.append(volume)

        slow_tenkan_vwap = rolling_vwap(
            self._highs,
            self._lows,
            self._closes,
            self._volumes,
            int(self.config.slow_tenkan_period),
        )
        slow_kijun_vwap = rolling_vwap(
            self._highs,
            self._lows,
            self._closes,
            self._volumes,
            int(self.config.slow_kijun_period),
        )
        fast_tenkan_vwap = rolling_vwap(
            self._highs,
            self._lows,
            self._closes,
            self._volumes,
            int(self.config.fast_tenkan_period),
        )
        # Pine uses typicalPriceKS (not KF) for fast Kijun volume weighting.
        fast_kijun_vwap = self._fast_kijun_vwap_pine()
        if (
            slow_tenkan_vwap is None
            or slow_kijun_vwap is None
            or fast_tenkan_vwap is None
            or fast_kijun_vwap is None
        ):
            return None

        self._slow_tenkan_hist.append(slow_tenkan_vwap)
        self._slow_kijun_hist.append(slow_kijun_vwap)
        self._fast_tenkan_hist.append(fast_tenkan_vwap)
        self._fast_kijun_hist.append(fast_kijun_vwap)

        slow_tenkan = self._lead_line(self._slow_tenkan_hist, int(self.config.slow_tenkan_period))
        slow_kijun = self._lead_line(self._slow_kijun_hist, int(self.config.slow_kijun_period))
        fast_tenkan = self._lead_line(self._fast_tenkan_hist, int(self.config.fast_tenkan_period))
        fast_kijun = self._lead_line(self._fast_kijun_hist, int(self.config.fast_kijun_period))
        if slow_tenkan is None or slow_kijun is None or fast_tenkan is None or fast_kijun is None:
            return None

        slow_lead = (slow_tenkan + slow_kijun) / 2.0
        fast_lead = (fast_tenkan + fast_kijun) / 2.0
        bb_lead = (fast_lead + slow_lead) / 2.0
        self._bb_lead_hist.append(bb_lead)
        if len(self._bb_lead_hist) < int(self.config.bb_length):
            self._prev_fast_lead = fast_lead
            self._prev_slow_lead = slow_lead
            return None

        bb_window = list(self._bb_lead_hist)
        basis = sum(bb_window) / len(bb_window)
        variance = sum((x - basis) ** 2 for x in bb_window) / len(bb_window)
        upper = basis + float(self.config.bb_mult) * sqrt(variance)

        if prev_close is None:
            self._prev_fast_lead = fast_lead
            self._prev_slow_lead = slow_lead
            return None
        delta = close - prev_close
        tsv_contrib = volume * delta if delta != 0.0 else 0.0
        self._tsv_hist.append(tsv_contrib)
        if len(self._tsv_hist) < int(self.config.tsv_length):
            self._prev_fast_lead = fast_lead
            self._prev_slow_lead = slow_lead
            return None
        tsv = sum(self._tsv_hist)
        self._tsv_ema = ema_next(self._tsv_ema, tsv, int(self.config.tsv_ema_period))
        if self._tsv_ema is None or self._prev_fast_lead is None or self._prev_slow_lead is None:
            self._prev_fast_lead = fast_lead
            self._prev_slow_lead = slow_lead
            return None

        entry_sig = (
            fast_lead > self._prev_fast_lead
            and slow_lead > self._prev_slow_lead
            and tsv > 0.0
            and tsv > self._tsv_ema
            and close > upper
        )
        exit_sig = fast_lead < self._prev_fast_lead and slow_lead < self._prev_slow_lead
        self._prev_fast_lead = fast_lead
        self._prev_slow_lead = slow_lead
        if not trade:
            return None
        return entry_sig, exit_sig

    def _fast_kijun_vwap_pine(self) -> float | None:
        period = int(self.config.fast_kijun_period)
        if len(self._highs) < period:
            return None
        tp_vol = 0.0
        vol_sum = 0.0
        for h, l, c, v in zip(
            list(self._highs)[-period:],
            list(self._lows)[-period:],
            list(self._closes)[-period:],
            list(self._volumes)[-period:],
            strict=True,
        ):
            typical_ks = (h + l + c) / 3.0
            tp_vol += typical_ks * v
            vol_sum += v
        if vol_sum <= 0.0:
            return None
        return tp_vol / vol_sum

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        """Submit one opening market order sized by the shared V3 contract."""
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

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (None without a record)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state).

        A net position without a strategy position record exits rather than stay unprotected.
        """
        entry = self._avg_entry()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._volumes.clear()
        self._slow_tenkan_hist.clear()
        self._slow_kijun_hist.clear()
        self._fast_tenkan_hist.clear()
        self._fast_kijun_hist.clear()
        self._bb_lead_hist.clear()
        self._tsv_hist.clear()
        self._tsv_ema = None
        self._prev_fast_lead = None
        self._prev_slow_lead = None
