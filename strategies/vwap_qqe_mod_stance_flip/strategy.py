from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import (
    ExponentialMovingAverage,
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
)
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


STRATEGY_SLUG = "vwap-qqe-mod-stance-flip"


def population_stdev(values: list[float]) -> float:
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return sqrt(variance)


class VwapQqeModStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    qqe_length: PositiveInt = 14
    qqe_smoothing: PositiveInt = 5
    qqe_filter_length: PositiveInt = 5
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class VwapQqeModStanceFlip(Strategy):
    """VWAP-style volume SMA vs custom QQE-Mod band sticky long/short flip.

    FMZ index 3664 (Volume-Weighted-Trend-Reversal-Strategy.md). Long when
    ``close > vwapValue`` and ``close > qqeModValue``; short when both below.
    Pine ``vwapValue`` is ``sma(close*volume,L)/sma(volume,L)`` (not session VWAP).
    QQE-Mod uses EMA/RSI-smoothed j sign to pick upper or lower stdev band.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. V3: ``order_fraction`` of initial
    capital x leverage under the Runtime exposure cap replaces Pine default qty;
    reversals close reduce-only first and open once flat; an added ``stop_loss_pct``
    from the actual average fill latches reduce-only closes.

    Changelog 2026-08-17: initial port.
    """

    def __init__(self, config: VwapQqeModStanceFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100.0)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.qqe_length)
        self._pv_sma = SimpleMovingAverage(length)
        self._vol_sma = SimpleMovingAverage(length)
        self._ema_source = ExponentialMovingAverage(length)
        self._rsi = RelativeStrengthIndex(length, ma_type=MovingAverageType.WILDER)
        self._diff_history: deque[float] = deque(maxlen=length)
        self._j: float | None = None
        self._qqe_mod_value: float | None = None
        self._vwap_value: float | None = None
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
        if self._has_pending():
            self._guard(bar)
            return
        signals = self._advance(bar, trade=True)
        if self._guard(bar) or signals is None:
            return
        buy_signal, sell_signal = signals
        if not buy_signal and not sell_signal:
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if buy_signal:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            elif not is_long:
                self._open(OrderSide.BUY, close)
        elif sell_signal:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            elif not is_short:
                self._open(OrderSide.SELL, close)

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

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._pv_sma.update_raw(close * volume)
        self._vol_sma.update_raw(volume)
        self._ema_source.update_raw(close)
        self._rsi.update_raw(close)
        if (
            not self._pv_sma.initialized
            or not self._vol_sma.initialized
            or not self._ema_source.initialized
            or not self._rsi.initialized
        ):
            return None

        vol_avg = float(self._vol_sma.value)
        self._vwap_value = float(self._pv_sma.value) / vol_avg if vol_avg > 0.0 else close
        ema_source = float(self._ema_source.value)
        rsi_value = float(self._rsi.value)
        smooth = int(self.config.qqe_smoothing)
        if self._j is None:
            self._j = rsi_value - 50.0
        else:
            self._j = (1.0 - 1.0 / smooth) * self._j + (1.0 / smooth) * (rsi_value - 50.0)

        diff = close - ema_source
        self._diff_history.append(diff)
        if len(self._diff_history) < int(self.config.qqe_length):
            return None
        stdev = population_stdev(list(self._diff_history))
        filter_len = float(self.config.qqe_filter_length)
        upper_band = ema_source + filter_len * stdev
        lower_band = ema_source - filter_len * stdev
        self._qqe_mod_value = upper_band if self._j > 0.0 else lower_band

        if not trade or self._vwap_value is None or self._qqe_mod_value is None:
            return None
        buy_signal = close > self._vwap_value and close > self._qqe_mod_value
        sell_signal = close < self._vwap_value and close < self._qqe_mod_value
        return buy_signal, sell_signal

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

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only first; open the new side once flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _on_flat(self) -> None:
        """No per-position state to clear."""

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
        self._pv_sma.reset()
        self._vol_sma.reset()
        self._ema_source.reset()
        self._rsi.reset()
        self._diff_history.clear()
        self._j = None
        self._qqe_mod_value = None
        self._vwap_value = None
