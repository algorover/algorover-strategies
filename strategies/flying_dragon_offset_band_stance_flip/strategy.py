from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "flying-dragon-offset-band-stance-flip"


class _HullMovingAverage:
    def __init__(self, length: int) -> None:
        self.length = length
        self.values: deque[float] = deque(maxlen=max(length * 3, length + 4))
        self._hull_raw: deque[float] = deque(maxlen=max(length * 2, length + 4))
        self.value = 0.0
        self.initialized = False

    @staticmethod
    def _wma(values: list[float], length: int) -> float:
        window = values[-length:]
        weights = range(1, len(window) + 1)
        return sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)

    def update(self, value: float) -> None:
        self.values.append(value)
        values = list(self.values)
        n = min(len(values), self.length)
        half = max(1, self.length // 2)
        sqrt_len = max(1, round(math.sqrt(self.length)))
        wma_half = self._wma(values, min(len(values), half))
        wma_full = self._wma(values, n)
        hull_raw = 2.0 * wma_half - wma_full
        self._hull_raw.append(hull_raw)
        hull_values = list(self._hull_raw)
        self.value = self._wma(hull_values, min(len(hull_values), sqrt_len))
        self.initialized = len(self.values) >= self.length

    def reset(self) -> None:
        self.__init__(self.length)


class FlyingDragonOffsetBandStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma1_length: PositiveInt = 35
    ma2_offset: PositiveInt = 4
    ma3_offset: PositiveInt = 6
    ma4_length: PositiveInt = 22
    ma4_offset: PositiveInt = 2
    risk_level: str = "Medium"
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class FlyingDragonOffsetBandStanceFlip(Strategy):
    """Flying Dragon offset MA band sticky stance flip.

    FMZ index 5679 (飞龙趋势策略Flying-Dragon-Trend-Strategy.md). Executable Pine
    compares close to offset HMA(35) and offset SMA(22) bands per ``riskLevel``;
    default Medium uses close vs ma3 (HMA offset 6). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Plot-only band colors omitted.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    stance flip closes reduce-only first and opens the new side only once the
    strategy is flat with no working orders. The source's optional ``useStop``
    percent stop (default off, anchored at the signal close) is replaced by an
    always-on ``stop_loss_pct`` measured from the actual average fill on
    completed bars; a hit cancels orders and latches reduce-only closes until
    actually flat.
    """

    def __init__(self, config: FlyingDragonOffsetBandStanceFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        valid_levels = {"Highest", "High", "Medium", "Low", "Lowest"}
        if config.risk_level not in valid_levels:
            raise ValueError(f"risk_level must be one of {sorted(valid_levels)}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hma = _HullMovingAverage(int(config.ma1_length))
        self._sma = SimpleMovingAverage(int(config.ma4_length))
        self._ma1_history: deque[float] = deque(maxlen=16)
        self._sma_history: deque[float] = deque(maxlen=8)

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
        # A flip that could not open before the next bar is stale.
        self._pending_reversal = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if not self._exit_pending and (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            self._advance(bar, trade=False)
            self._run_exit_latch(is_long, is_short)
            return
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending():
            return

        close = bar.close.as_double()
        if long_sig and self.config.allow_long and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and self.config.allow_short and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _offset_value(self, history: deque[float], offset: int) -> float | None:
        if len(history) <= offset:
            return None
        return history[-(offset + 1)]

    def _signals(self, close: float, ma1: float, ma2: float | None, ma3: float | None, ma4: float | None) -> tuple[bool, bool]:
        level = self.config.risk_level
        if level == "Highest":
            return close > ma1, close < ma1
        if level == "High":
            if ma2 is None:
                return False, False
            return close > ma2, close < ma2
        if level == "Medium":
            if ma3 is None:
                return False, False
            return close > ma3, close < ma3
        if level == "Low":
            if ma4 is None:
                return False, False
            return close > ma4, close < ma4
        if ma2 is None or ma3 is None or ma4 is None:
            return False, False
        long_sig = ma1 > ma2 and ma1 > ma3 and ma1 > ma4
        short_sig = ma1 < ma2 and ma1 < ma3 and ma1 < ma4
        return long_sig, short_sig

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._hma.update(close)
        self._sma.update_raw(close)
        if not self._hma.initialized or not self._sma.initialized:
            return False, False

        ma1 = self._hma.value
        self._ma1_history.append(ma1)
        self._sma_history.append(float(self._sma.value))
        ma2 = self._offset_value(self._ma1_history, int(self.config.ma2_offset))
        ma3 = self._offset_value(self._ma1_history, int(self.config.ma3_offset))
        ma4 = self._offset_value(self._sma_history, int(self.config.ma4_offset))
        long_sig, short_sig = self._signals(close, ma1, ma2, ma3, ma4)
        if not trade:
            return False, False
        return long_sig, short_sig

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing fill price latches an exit."""
        entry = self._average_fill()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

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

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hma.reset()
        self._sma.reset()
        self._ma1_history.clear()
        self._sma_history.clear()
        self._pending_reversal = None
        self._exit_pending = False
