from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def money_flow_index(
    typical: deque[float],
    volumes: deque[float],
    period: int,
) -> float | None:
    if len(typical) < period + 1 or len(volumes) < period + 1:
        return None
    pos = neg = 0.0
    typ = list(typical)[-(period + 1) :]
    vol = list(volumes)[-(period + 1) :]
    for i in range(1, len(typ)):
        raw = typ[i] * vol[i]
        if typ[i] > typ[i - 1]:
            pos += raw
        elif typ[i] < typ[i - 1]:
            neg += raw
    if neg <= 0.0:
        return 100.0 if pos > 0.0 else 50.0
    return 100.0 - (100.0 / (1.0 + pos / neg))


STRATEGY_SLUG = "mfi-rsi-stochrsi-sync-flip"


class MfiRsiStochrsiSyncFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    mfi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    oversold_threshold: PositiveFloat = 20.0
    overbought_threshold: PositiveFloat = 80.0
    stop_loss_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.45


class MfiRsiStochrsiSyncFlip(Strategy):
    """MFI + RSI + Stoch RSI simultaneous oversold/overbought entries.

    FMZ index 3750 (Cryptocurrency-Trading-Strategy-Combining-Multiple-Momentum-Indicators.md).
    Long when MFI, RSI (hlc3), and Stoch RSI K/D are all below the oversold threshold;
    short when all exceed the overbought threshold. Pine ``Very good`` default 20/80.
    Percent stop brackets mirror Pine ``strategy.exit`` at 20%. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    The RSI leg compares the Nautilus ``RelativeStrengthIndex`` value (0-1 scale) with the
    0-100 thresholds, so with the default 20/80 thresholds the RSI long condition is always
    true and the short condition never fires; this signal behaviour is kept unchanged.

    One net position. Opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot. A flip against an open position (or an
    entry on the bar a stop close was submitted) closes reduce-only first and defers the
    new entry until ``on_position_closed`` proves the account flat with no pending orders.
    After a restart an open position without a recorded stop gets the stop rebuilt from
    the actual average entry price; a net position without a strategy position record is
    closed through a persistent exit latch (cancel orders, keep closing until flat).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flips,
    stop rebuild on restart and exit latch.
    """

    def __init__(self, config: MfiRsiStochrsiSyncFlipConfig) -> None:
        super().__init__(config)
        if config.oversold_threshold >= config.overbought_threshold:
            raise ValueError("oversold_threshold must be below overbought_threshold")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi_hlc = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._rsi_close = RelativeStrengthIndex(
            int(config.stoch_length),
            ma_type=MovingAverageType.WILDER,
        )
        hist = max(config.mfi_length, config.stoch_length) + config.smooth_k + config.smooth_d + 5
        self._typical: deque[float] = deque(maxlen=hist)
        self._volumes: deque[float] = deque(maxlen=hist)
        self._rsi_close_hist: deque[float] = deque(maxlen=hist)
        self._k_raw: deque[float] = deque(maxlen=hist)
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if signals is None or self._has_pending():
            return
        long_sig, short_sig, mfi, rsi, k, d = signals
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        closing = False
        if is_long or is_short:
            if not self._ensure_stop(is_long=is_long):
                # Net position without a strategy position record: exit, never hold unprotected.
                self._latch_exit(True)
                return
            if is_long and low <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = 0.0
                is_long = False
                closing = True
            elif is_short and high >= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = 0.0
                is_short = False
                closing = True
        pct = float(self.config.stop_loss_pct) / 100.0
        if long_sig and not is_long:
            self._open(OrderSide.BUY, close, close * (1.0 - pct), close_first=is_short, closing=closing)
        elif short_sig and not is_short:
            self._open(OrderSide.SELL, close, close * (1.0 + pct), close_first=is_long, closing=closing)

    def _open(self, side: OrderSide, price: float, stop: float, *, close_first: bool,
              closing: bool) -> None:
        if close_first or closing:
            # Close the old side first; open only once actually flat with nothing pending.
            self._deferred_entry = (side, price, stop)
            if close_first:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price, stop)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._stop_price = 0.0
        if self._deferred_entry is None:
            return
        side, price, stop = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, stop)

    def _ensure_stop(self, *, is_long: bool) -> bool:
        """Rebuild a missing stop from the actual average entry; False when no record exists."""
        if self._stop_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        pct = float(self.config.stop_loss_pct) / 100.0
        self._stop_price = entry * (1.0 - pct) if is_long else entry * (1.0 + pct)
        return True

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
        self._stop_price = 0.0
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = max(bar.volume.as_double(), 0.0)
        typical = (high + low + close) / 3.0
        self._typical.append(typical)
        self._volumes.append(volume)
        self._rsi_hlc.update_raw(typical)
        self._rsi_close.update_raw(close)
        if not self._rsi_hlc.initialized or not self._rsi_close.initialized:
            return None
        self._rsi_close_hist.append(self._rsi_close.value)
        raw = self._raw_stoch()
        if raw is not None:
            self._k_raw.append(raw)
        k = self._smooth_k()
        d = self._smooth_d()
        mfi = money_flow_index(self._typical, self._volumes, int(self.config.mfi_length))
        if mfi is None or k is None or d is None:
            return None
        rsi = self._rsi_hlc.value
        os_level = float(self.config.oversold_threshold)
        ob_level = float(self.config.overbought_threshold)
        long_sig = mfi < os_level and rsi < os_level and k < os_level and d < os_level
        short_sig = mfi > ob_level and rsi > ob_level and k > ob_level and d > ob_level
        return long_sig, short_sig, mfi, rsi, k, d

    def _raw_stoch(self) -> float | None:
        period = int(self.config.stoch_length)
        if len(self._rsi_close_hist) < period:
            return None
        window = list(self._rsi_close_hist)[-period:]
        lo, hi = min(window), max(window)
        return 50.0 if hi <= lo else 100.0 * (window[-1] - lo) / (hi - lo)

    def _smooth_k(self) -> float | None:
        if len(self._k_raw) < int(self.config.smooth_k):
            return None
        recent = list(self._k_raw)[-int(self.config.smooth_k) :]
        return sum(recent) / len(recent)

    def _smooth_d(self) -> float | None:
        k = self._smooth_k()
        if k is None:
            return None
        if len(self._k_raw) < int(self.config.smooth_k) + int(self.config.smooth_d) - 1:
            return None
        ks: list[float] = []
        for end in range(int(self.config.smooth_k), len(self._k_raw) + 1):
            seg = list(self._k_raw)[end - int(self.config.smooth_k) : end]
            ks.append(sum(seg) / len(seg))
        if len(ks) < int(self.config.smooth_d):
            return None
        return sum(ks[-int(self.config.smooth_d) :]) / int(self.config.smooth_d)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self._stop_price = stop
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._rsi_hlc.reset()
        self._rsi_close.reset()
        self._typical.clear()
        self._volumes.clear()
        self._rsi_close_hist.clear()
        self._k_raw.clear()
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
