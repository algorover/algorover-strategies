from __future__ import annotations

from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "wave-trend-cmf-filter-exit"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def wave_trend_ci(*, ap: float, esa: float, d: float) -> float:
    if d <= 0.0:
        return 0.0
    return (ap - esa) / (0.015 * d)


class WaveTrendCmfFilterExitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 10
    average_length: PositiveInt = 21
    cmf_length: PositiveInt = 20
    wt_long_threshold: float = -60.0
    wt_short_threshold: float = 60.0
    cmf_long_entry: float = -0.20
    cmf_short_entry: float = 0.20
    cmf_long_exit: float = 0.18
    cmf_short_exit: float = -0.18
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    warmup_days: PositiveInt = 30


class WaveTrendCmfFilterExit(Strategy):
    """WaveTrend extreme with Chaikin Money Flow entries and CMF exits.

    FMZ index 3496 (WaveTrend-and-CMF-Based-Trend-Following-Strategy.md).
    Pine: long when ``wt1 < -60`` and ``cmf < -0.20``; short when ``wt1 > 60``
    and ``cmf > 0.20``; close long when ``cmf > 0.18``; close short when
    ``cmf < -0.18``. CMF uses SUM aggregation with volume exponent 1.0.
    Backtest header ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL`` (article text
    mentions 15m; executable Pine wins). OB/OS plot levels are display-only.

    V3: opening size is managed ``order_fraction`` sizing under the Runtime exposure
    snapshot; flips close reduce-only first and open the new side once flat; an added
    ``stop_loss_pct`` from the actual entry latches reduce-only closes until flat.
    """

    def __init__(self, config: WaveTrendCmfFilterExitConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._esa: float | None = None
        self._d: float | None = None
        self._wt1: float | None = None
        self._prev_close: float | None = None
        self._cmf_ads: deque[float] = deque(maxlen=int(config.cmf_length))
        self._cmf_vols: deque[float] = deque(maxlen=int(config.cmf_length))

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        state = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None:
            return

        close = bar.close.as_double()
        wt1 = state["wt1"]
        cmf = state["cmf"]
        closing = False
        side = None

        if is_long and cmf > float(self.config.cmf_long_exit):
            closing = True
            is_long = False

        if is_short and cmf < float(self.config.cmf_short_exit):
            closing = True
            is_short = False

        long_sig = wt1 < float(self.config.wt_long_threshold) and cmf < float(self.config.cmf_long_entry)
        short_sig = wt1 > float(self.config.wt_short_threshold) and cmf > float(self.config.cmf_short_entry)

        if long_sig:
            if is_short:
                closing = True
                is_short = False
            if not is_long and not self._has_pending():
                side = OrderSide.BUY
        elif short_sig:
            if is_long:
                closing = True
                is_long = False
            if not is_short and not self._has_pending():
                side = OrderSide.SELL

        if closing:
            # Close first; any new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        ap = (high + low + close) / 3.0
        n1 = int(self.config.channel_length)
        n2 = int(self.config.average_length)
        self._esa = ema_next(self._esa, ap, n1)
        self._d = ema_next(self._d, abs(ap - self._esa), n1)
        ci = wave_trend_ci(ap=ap, esa=self._esa, d=self._d)
        self._wt1 = ema_next(self._wt1, ci, n2)

        prev_close = self._prev_close
        if prev_close is not None:
            trl = min(low, prev_close)
            trh = max(high, prev_close)
            if trh == trl:
                ad = 0.0
            else:
                ad = ((2.0 * close - trh - trl) / (trh - trl)) * volume
            self._cmf_ads.append(ad)
            self._cmf_vols.append(volume)

        self._prev_close = close

        if self._wt1 is None or len(self._cmf_ads) < int(self.config.cmf_length):
            return None

        cmf = sum(self._cmf_ads) / sum(self._cmf_vols)
        if not trade:
            return {"wt1": float(self._wt1), "cmf": float(cmf)}
        return {"wt1": float(self._wt1), "cmf": float(cmf)}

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

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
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
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._enter(*entry)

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

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._esa = None
        self._d = None
        self._wt1 = None
        self._prev_close = None
        self._cmf_ads.clear()
        self._cmf_vols.clear()
