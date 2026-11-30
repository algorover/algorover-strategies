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


STRATEGY_SLUG = "price-friction-zone-trend"


def fir_filter(src: float, history: deque[float]) -> float:
    s1 = history[-1] if len(history) >= 1 else 0.0
    s2 = history[-2] if len(history) >= 2 else 0.0
    s3 = history[-3] if len(history) >= 3 else 0.0
    return (4.0 * src + 3.0 * s1 + 2.0 * s2 + s3) / 10.0


def calc_friction(close: float, highs: list[float], lows: list[float], barsback: int) -> float:
    friction = 0.0
    for i in range(1, barsback + 1):
        if i >= len(highs):
            break
        hi = highs[-1 - i]
        lo = lows[-1 - i]
        if hi >= close and lo <= close:
            friction += (1.0 + barsback) / (i + barsback)
    return friction


class PriceFrictionZoneTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    barsback: PositiveInt = 500
    friction_level: PositiveInt = 50
    trade_level: int = -10
    range_bars: PositiveInt = 100
    band_shift: PositiveInt = 5
    enable_short: bool = True
    min_bars: PositiveInt = 20
    warmup_days: PositiveInt = 40
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PriceFrictionZoneTrend(Strategy):
    """Price friction zone breakout with FIR trend filter.

    FMZ index 3017 (基于价格摩擦区的趋势追踪策略Trend-Following-Strategy-Based-on-Price-Friction-Zones.md).
    Executable Pine: friction dwell score vs shifted ``lowf2`` / ``midf`` bands; FIR trend
    for direction; long/short on low-friction breakout, exit on opposite signal or
    ``friction > midf[5]``. Chart TF from backtest header is 1h
    (``1-HOUR-LAST-EXTERNAL``).

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction`` that stood in for Pine equity sizing). An entry against an open
    (or just-closed) position closes reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending (the port closed and opened in the
    same bar). The friction exits are kept; the source has no loss exit, so
    ``stop_loss_pct`` closes when a completed bar breaches that distance from the actual
    average entry (also after a restart); a net position without a strategy position record
    is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PriceFrictionZoneTrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        max_hist = int(config.barsback) + 5
        self._highs: deque[float] = deque(maxlen=max_hist)
        self._lows: deque[float] = deque(maxlen=max_hist)
        self._closes: deque[float] = deque(maxlen=8)
        self._friction_hist: deque[float] = deque(maxlen=int(config.range_bars) + 10)
        self._lowf2_hist: deque[float] = deque(maxlen=int(config.band_shift) + 2)
        self._midf_hist: deque[float] = deque(maxlen=int(config.band_shift) + 2)
        self._prev_fir: float | None = None
        self._bar_count = 0
        self._fl = float(config.friction_level) / 100.0
        self._tl = float(config.trade_level) / 100.0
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        if signals["long"]:
            if is_short:
                self._flip(OrderSide.BUY, close)
                is_short = False
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        closing = False
        if (signals["short"] or signals["end"]) and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long, closing = False, True
        if signals["short"] and self.config.enable_short and not is_short:
            if closing:
                # The long close was just submitted: open only once flat with nothing pending.
                self._deferred_entry = (OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)
        if (signals["long"] or signals["end"]) and self.config.enable_short and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._bar_count += 1

        if len(self._highs) < int(self.config.barsback) + 1:
            self._closes.append(close)
            return None

        friction = calc_friction(close, list(self._highs), list(self._lows), int(self.config.barsback))
        self._friction_hist.append(friction)
        if len(self._friction_hist) < int(self.config.range_bars):
            self._closes.append(close)
            return None

        window = list(self._friction_hist)[-int(self.config.range_bars) :]
        lowf = min(window)
        highf = max(window)
        midf = lowf * (1.0 - self._fl) + highf * self._fl
        lowf2 = lowf * (1.0 - self._tl) + highf * self._tl
        self._lowf2_hist.append(lowf2)
        self._midf_hist.append(midf)

        shift = int(self.config.band_shift)
        if len(self._lowf2_hist) <= shift or len(self._closes) < 4:
            self._closes.append(close)
            return None

        lowf2_shifted = list(self._lowf2_hist)[-1 - shift]
        midf_shifted = list(self._midf_hist)[-1 - shift]
        fir = fir_filter(close, self._closes)
        trend = 1 if self._prev_fir is not None and fir > self._prev_fir else -1
        self._prev_fir = fir
        self._closes.append(close)

        if self._bar_count <= int(self.config.min_bars):
            return None

        long_sig = friction < lowf2_shifted and trend == 1
        short_sig = friction < lowf2_shifted and trend == -1
        end_sig = friction > midf_shifted
        return {"long": long_sig, "short": short_sig, "end": end_sig}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._friction_hist.clear()
        self._lowf2_hist.clear()
        self._midf_hist.clear()
        self._prev_fir = None
        self._bar_count = 0
        self._exit_pending = False
        self._deferred_entry = None
