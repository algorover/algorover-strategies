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


STRATEGY_SLUG = "hma-ichimoku-donchian-stance-flip"

class _WmaStream:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        denom = self.period * (self.period + 1) / 2.0
        return sum((index + 1) * item for index, item in enumerate(self._values)) / denom


class _DoubleHullLine:
    """Pine double-Hull pair: WMA(diff, round(sqrt(keh))) on one price stream."""

    def __init__(self, keh: int) -> None:
        half = max(1, keh // 2)
        root = max(1, round(keh**0.5))
        self._half = _WmaStream(half)
        self._full = _WmaStream(keh)
        self._root = _WmaStream(root)

    def update(self, close: float) -> float | None:
        half = self._half.update(close)
        full = self._full.update(close)
        if half is None or full is None:
            return None
        return self._root.update(2.0 * half - full)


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


class HmaIchimokuDonchianStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_length: PositiveInt = 12
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 24
    senkou_b_period: PositiveInt = 51
    displacement: PositiveInt = 24
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HmaIchimokuDonchianStanceFlip(Strategy):
    """Double Hull MA plus Ichimoku/Donchian composite stance flip.

    FMZ index 5732 (高级复合均线与市场动量趋势捕捉策略-Advanced-Composite-Moving-
    Average-and-Market-Momentum-Trend-Capture-Strategy.md). Pine ``n1/n2`` double-Hull
    on ``close`` / ``close[1]``; Ichimoku spans via Donchian midlines; long/short
    entries and ``strategy.close`` on the documented AND/OR blocks. No backtest period
    in source — ``1-HOUR-LAST-EXTERNAL`` default.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. An entry against an
    open opposite position closes it reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending. The added ``stop_loss_pct``
    (not in the source) closes when a completed bar breaches that distance from the
    actual average entry (so it also covers a restart); a net position without a
    strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: HmaIchimokuDonchianStanceFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        keh = int(config.hull_length)
        self._n1 = _DoubleHullLine(keh)
        self._n2 = _DoubleHullLine(keh)
        self._tenkan = _DonchianMid(int(config.tenkan_period))
        self._kijun = _DonchianMid(int(config.kijun_period))
        self._senkou_b = _DonchianMid(int(config.senkou_b_period))
        disp = int(config.displacement)
        self._senkou_a_hist: deque[float] = deque(maxlen=disp)
        self._senkou_b_hist: deque[float] = deque(maxlen=disp)
        self._close_hist: deque[float] = deque(maxlen=disp)
        self._prev_close: float | None = None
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
        long_entry, short_entry, close_long, close_short = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        if not (long_entry or short_entry or close_long or close_short):
            return

        if close_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
        elif close_short and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
        elif long_entry and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_entry and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close

        n1 = self._n1.update(close)
        n2 = self._n2.update(prev_close) if prev_close is not None else None
        self._tenkan.update(high, low)
        self._kijun.update(high, low)
        self._senkou_b.update(high, low)
        self._close_hist.append(close)
        self._prev_close = close

        if not (
            n1 is not None
            and n2 is not None
            and self._tenkan.initialized
            and self._kijun.initialized
            and self._senkou_b.initialized
        ):
            return False, False, False, False

        tenkan = float(self._tenkan.value or 0.0)
        kijun = float(self._kijun.value or 0.0)
        senkou_a = (tenkan + kijun) / 2.0
        senkou_b_val = float(self._senkou_b.value or 0.0)
        self._senkou_a_hist.append(senkou_a)
        self._senkou_b_hist.append(senkou_b_val)

        disp = int(self.config.displacement)
        if len(self._senkou_a_hist) < disp or len(self._close_hist) < disp:
            return False, False, False, False

        senkou_a_lag = self._senkou_a_hist[0]
        senkou_b_lag = self._senkou_b_hist[0]
        chikou = self._close_hist[0]
        senkou_h = max(senkou_a_lag, senkou_b_lag)
        senkou_l = min(senkou_a_lag, senkou_b_lag)

        if not trade:
            return False, False, False, False

        long_entry = (
            n1 > n2
            and close > n2
            and close > chikou
            and close > senkou_h
            and (tenkan >= kijun or close > kijun)
        )
        short_entry = (
            n1 < n2
            and close < n2
            and close < chikou
            and close < senkou_l
            and (tenkan <= kijun or close < kijun)
        )
        close_long = n1 < n2 and (
            close < n2
            or tenkan < kijun
            or close < tenkan
            or close < kijun
            or close < senkou_h
            or close < chikou
        )
        close_short = n1 > n2 and (
            close > n2
            or tenkan > kijun
            or close > tenkan
            or close > kijun
            or close > senkou_l
            or close > chikou
        )
        return long_entry, short_entry, close_long, close_short

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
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
        keh = int(self.config.hull_length)
        self._n1 = _DoubleHullLine(keh)
        self._n2 = _DoubleHullLine(keh)
        self._tenkan = _DonchianMid(int(self.config.tenkan_period))
        self._kijun = _DonchianMid(int(self.config.kijun_period))
        self._senkou_b = _DonchianMid(int(self.config.senkou_b_period))
        self._senkou_a_hist.clear()
        self._senkou_b_hist.clear()
        self._close_hist.clear()
        self._prev_close = None
        self._exit_pending = False
        self._deferred_entry = None
