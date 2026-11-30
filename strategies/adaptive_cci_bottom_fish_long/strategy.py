from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import fmean

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


def cci(values: list[float] | tuple[float, ...]) -> float | None:
    if not values:
        return None
    average = fmean(values)
    mean_deviation = fmean(abs(value - average) for value in values)
    if mean_deviation <= 1e-12:
        return 0.0
    return (values[-1] - average) / (0.015 * mean_deviation)


def adaptive_entry_level(
    cci_history: deque[float],
    default_level: float,
    rules: tuple[tuple[int, float], ...],
) -> float:
    entry_level = default_level
    for lookback, level in rules:
        if len(cci_history) < lookback:
            continue
        window = list(cci_history)[-lookback:]
        if min(window) > level:
            entry_level = level
    return entry_level


class AdaptiveCciBottomFishLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cci_length: PositiveInt = 20
    default_entry_level: float = -145.0
    level_90: float = -90.0
    level_70: float = -70.0
    level_50: float = -50.0
    level_4: float = -4.0
    level_0: float = 0.0
    level_25: float = 25.0
    level_50_pos: float = 50.0
    level_70_pos: float = 70.0
    lookback_40: PositiveInt = 40
    lookback_50: PositiveInt = 50
    lookback_60: PositiveInt = 60
    lookback_90: PositiveInt = 90
    lookback_120: PositiveInt = 120
    lookback_140: PositiveInt = 140
    lookback_160: PositiveInt = 160
    lookback_180: PositiveInt = 180
    trail_offset_pct: PositiveFloat = 0.01
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 30


class AdaptiveCciBottomFishLong(Strategy):
    """Adaptive CCI oversold entry with USD trailing stop exit.

    FMZ index 4757 (Extended-Adaptive-CCI-Bottom-Fishing-Trading-Strategy-for-Commodities.md).
    Long when ``ta.cci`` falls below a dynamically tightened oversold level derived from
    sequential ``ta.lowest(cci, lookback)`` gates (-145 through +70). Exit via Pine
    ``strategy.exit`` trailing stop with ``trail_offset`` 10 USD converted to
    ``trail_offset_pct`` (0.01% ≈ $10 at ~$100k). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Long-only; managed ``order_fraction`` replaces Pine fixed qty=1.

    Changelog 2026-08-20: review — ``trail_offset_usd`` → ``trail_offset_pct``.
    """

    def __init__(self, config: AdaptiveCciBottomFishLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hold_bars = 0
        maxlen = max(
            int(config.lookback_180),
            int(config.cci_length),
        ) + 5
        self._typical: deque[float] = deque(maxlen=int(config.cci_length))
        self._cci_history: deque[float] = deque(maxlen=maxlen)
        self._peak_price = 0.0
        self._entry_rules = (
            (int(config.lookback_40), float(config.level_90)),
            (int(config.lookback_50), float(config.level_70)),
            (int(config.lookback_60), float(config.level_50)),
            (int(config.lookback_90), float(config.level_4)),
            (int(config.lookback_120), float(config.level_0)),
            (int(config.lookback_140), float(config.level_25)),
            (int(config.lookback_160), float(config.level_50_pos)),
            (int(config.lookback_180), float(config.level_70_pos)),
        )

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
        long_sig = self._advance(bar, trade=True)
        if self._has_pending():
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._flatten_if_risk_exit(high=high, low=low, is_long=is_long):
            return

        if long_sig and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        typical = (
            bar.high.as_double() + bar.low.as_double() + bar.close.as_double()
        ) / 3.0
        self._typical.append(typical)
        if len(self._typical) < int(self.config.cci_length):
            return False
        cci_val = cci(tuple(self._typical))
        if cci_val is None:
            return False
        self._cci_history.append(cci_val)
        if not trade:
            return False
        entry_level = adaptive_entry_level(
            self._cci_history,
            float(self.config.default_entry_level),
            self._entry_rules,
        )
        return cci_val < entry_level

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _mark_entry(self, price: float) -> None:
        self._peak_price = float(price)
        self._hold_bars = 0

    def _clear_risk_state(self) -> None:
        self._peak_price = 0.0
        self._hold_bars = 0

    def _risk_exit(self, *, high: float, low: float) -> bool:
        if self._peak_price > 0.0:
            self._peak_price = max(self._peak_price, high)
            trail_stop = self._peak_price * (
                1.0 - float(self.config.trail_offset_pct) / 100.0
            )
            if low <= trail_stop:
                return True
        return self._hold_bars >= int(self.config.max_hold_bars)

    def _flatten_if_risk_exit(self, *, high: float, low: float, is_long: bool) -> bool:
        if not is_long:
            return False
        self._hold_bars += 1
        if not self._risk_exit(high=high, low=low):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_risk_state()
        return True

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
            self._mark_entry(price)

    def _qty(self, price: float):
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        assert self.instrument is not None
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-cci-bottom-fish-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-cci-bottom-fish-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._typical.clear()
        self._cci_history.clear()
        self._clear_risk_state()
