from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbMultilevelBandTrendReversalFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 120
    bb_mult: PositiveFloat = 2.0
    exit_zone_bars: PositiveInt = 18
    exit_basis_bars: PositiveInt = 60
    trail_retreat_pct: PositiveFloat = 30.0
    warmup_days: PositiveInt = 90


class BbMultilevelBandTrendReversalFlip(Strategy):
    """BB band touch/cross entries with three-layer exits and band-distance trail.

    FMZ index 3879 (Multi-level-Bollinger-Bands-Trend-Following-and-Reversal-Trading-Strategy.md).
    Executable Pine: long on ``crossover(close, lower)`` or wick-below reclaim; short on
    ``crossunder(close, upper)`` or wick-above reject. Exits after X/Y bars on inner third
    zone / basis cross, plus ``strategy.exit`` trail from ``2 * (entry - lower)`` activation
    with ``(entry - lower) * (1 - Z/100)`` offset. Source ``period: 6d`` (Binance no 6d) →
    ``1-DAY-LAST-EXTERNAL``; bar-count inputs rescaled ×6 (20→120, X 3→18, Y 10→60).
    - 2026-08-17: Rescale C1 lengths for 6d→1d; trail distance uses current-band lower/upper.
    """

    def __init__(self, config: BbMultilevelBandTrendReversalFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len + 2)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._entry_price = 0.0
        self._bars_since_entry = 0
        self._side: str = "flat"
        self._trail_peak = 0.0
        self._trail_active = False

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
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._bars_since_entry += 1
            if self._manage_exits(close, high, low, signals):
                self._reset_position_state()
                is_long = is_short = False

        if signals["long"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_position_state()
            self._open("long", close, signals["lower"])
            is_long = True
        elif signals["short"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_position_state()
            self._open("short", close, signals["upper"])
            is_short = True

    def _bands(self) -> tuple[float, float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        dev = sqrt(sum((v - basis) ** 2 for v in window) / bb_len)
        offset = float(self.config.bb_mult) * dev
        return basis, basis + offset, basis - offset

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prior_close = self._prev_close
        prior_upper = self._prev_upper
        prior_lower = self._prev_lower
        self._closes.append(close)
        bands = self._bands()
        long_sig = short_sig = False
        basis = upper = lower = 0.0
        if bands is not None:
            basis, upper, lower = bands
            if prior_close is not None and prior_upper is not None and prior_lower is not None:
                long_sig = _crossed_over(prior_close, prior_lower, close, lower) or (
                    low < lower and close > lower
                )
                short_sig = _crossed_under(prior_close, prior_upper, close, upper) or (
                    high > upper and close < upper
                )
            self._prev_upper = upper
            self._prev_lower = lower
        self._prev_close = close
        if bands is None or not trade:
            return None
        return {
            "long": long_sig,
            "short": short_sig,
            "basis": basis,
            "upper": upper,
            "lower": lower,
        }

    def _open(self, side: str, entry: float, band_edge: float) -> None:
        qty = self._qty(entry)
        if qty is None:
            return
        self._side = side
        self._entry_price = entry
        self._bars_since_entry = 0
        self._trail_peak = entry
        self._trail_active = False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if side == "long" else OrderSide.SELL,
                quantity=qty,
            ),
        )

    def _manage_exits(
        self,
        close: float,
        high: float,
        low: float,
        signals: dict[str, float | bool],
    ) -> bool:
        basis = float(signals["basis"])
        upper = float(signals["upper"])
        lower = float(signals["lower"])
        x_bars = int(self.config.exit_zone_bars)
        y_bars = int(self.config.exit_basis_bars)
        if self._side == "long":
            zone_level = lower + (basis - lower) / 3.0
            if self._bars_since_entry >= x_bars and close < zone_level:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
            if self._bars_since_entry >= y_bars and close < basis:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
            distance = self._entry_price - lower
            z = float(self.config.trail_retreat_pct) / 100.0
            trail_offset = distance * (1.0 - z)
            trail_activate = self._entry_price + distance * 2.0
            self._trail_peak = max(self._trail_peak, high)
            if not self._trail_active and high >= trail_activate:
                self._trail_active = True
            if self._trail_active and low <= self._trail_peak - trail_offset:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
        elif self._side == "short":
            zone_level = upper - (upper - basis) / 3.0
            if self._bars_since_entry >= x_bars and close > zone_level:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
            if self._bars_since_entry >= y_bars and close > basis:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
            distance = upper - self._entry_price
            z = float(self.config.trail_retreat_pct) / 100.0
            trail_offset = distance * (1.0 - z)
            trail_activate = self._entry_price - distance * 2.0
            self._trail_peak = min(self._trail_peak, low)
            if not self._trail_active and low <= trail_activate:
                self._trail_active = True
            if self._trail_active and high >= self._trail_peak + trail_offset:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
        return False

    def _reset_position_state(self) -> None:
        self._entry_price = 0.0
        self._bars_since_entry = 0
        self._side = "flat"
        self._trail_peak = 0.0
        self._trail_active = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, *, scale: float = 1.0):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                strategy_size_multiplier=float(scale),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-multilevel-band-trend-reversal-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug='bb-multilevel-band-trend-reversal-flip', instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._reset_position_state()
