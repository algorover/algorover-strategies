from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WmaStream:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        weights = range(1, self.period + 1)
        return sum(v * w for v, w in zip(self._values, weights, strict=True)) / sum(weights)


class _HmaStream:
    def __init__(self, period: int) -> None:
        half = max(1, period // 2)
        root = max(1, round(sqrt(period)))
        self._half = _WmaStream(half)
        self._full = _WmaStream(period)
        self._root = _WmaStream(root)

    def update(self, value: float) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        if half is None or full is None:
            return None
        return self._root.update(2.0 * half - full)


STRATEGY_SLUG = "mcginley-hma-slope-bracket-flip"


class McginleyHmaSlopeBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    mcg_length: PositiveInt = 50
    hma_length: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 5.0
    risk_reward_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class McginleyHmaSlopeBracketFlip(Strategy):
    """McGinley slope filter with HMA slope entries and percent brackets.

    FMZ index 5153 (简易跟踪趋势策略Simple-Trend-Following-Strategy.md). Executable Pine:
    long on rising HMA bar-to-bar when McGinley dynamic is rising; short on falling HMA when
    McGinley is falling; 5% stop and 10% take-profit (RRR 2); close on opposite HMA slope.
    Confirmation SMA filter defaults off. Source ``period: 4h`` maps to
    ``4-HOUR-LAST-EXTERNAL``. Managed ``order_fraction`` replaces Pine risk-based sizing.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot and are placed only when the account is flat with no pending
    orders. The stop/take-profit bracket is armed only when an entry order is submitted.
    A bracket hit cancels open orders and closes reduce-only, latching until actually flat
    with nothing pending. After a restart an open position without bracket state gets
    its bracket rebuilt from the actual average entry price; without a strategy position
    record it is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, bracket exit latch and
    restart bracket rebuild.
    Changelog 2026-08-20: initial port.
    """

    def __init__(self, config: McginleyHmaSlopeBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.stop_loss_pct * config.risk_reward_ratio >= 100:
            raise ValueError("stop_loss_pct x risk_reward_ratio must be below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hma = _HmaStream(int(config.hma_length))
        self._mcg_seed = ExponentialMovingAverage(int(config.mcg_length))
        self._mcg_value: float | None = None
        self._prev_mcg: float | None = None
        self._prev_hma: float | None = None
        self._prev_prev_hma: float | None = None
        self._is_long = False
        self._is_short = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_price <= 0.0:
            self._rebuild_bracket(is_long)
        latched = False
        if self._exit_pending or (
            in_position and self._bracket_hit(long=is_long, high=high, low=low)
        ):
            latched = self._latch_exit(in_position)
            is_long = is_short = False
        signals = self._advance(bar, trade=True)
        if latched or signals is None or self._has_pending():
            return
        if signals["close_long"] and (is_long or self._is_long):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_state()
            is_long = False
        if signals["close_short"] and (is_short or self._is_short):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_state()
            is_short = False
        if signals["enter_long"] and not is_long and self._is_flat():
            self._enter(OrderSide.BUY, close)
        elif signals["enter_short"] and not is_short and self._is_flat():
            self._enter(OrderSide.SELL, close)

    def _rebuild_bracket(self, is_long: bool) -> None:
        """Restore the bracket from the actual average entry, or latch-close without a record."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._exit_pending = True
            return
        self._arm_bracket(OrderSide.BUY if is_long else OrderSide.SELL, entry)

    def _arm_bracket(self, side: OrderSide, price: float) -> None:
        sl_frac = float(self.config.stop_loss_pct) / 100.0
        tp_frac = sl_frac * float(self.config.risk_reward_ratio)
        if side == OrderSide.BUY:
            self._is_long, self._is_short = True, False
            self._take_profit_price = price * (1.0 + tp_frac)
            self._stop_price = price * (1.0 - sl_frac)
        else:
            self._is_long, self._is_short = False, True
            self._take_profit_price = price * (1.0 - tp_frac)
            self._stop_price = price * (1.0 + sl_frac)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_state()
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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        close = bar.close.as_double()
        self._mcg_seed.update_raw(close)
        if self._mcg_seed.initialized:
            if self._mcg_value is None:
                self._mcg_value = float(self._mcg_seed.value)
            else:
                length = int(self.config.mcg_length)
                ratio = close / self._mcg_value if self._mcg_value != 0.0 else 1.0
                self._mcg_value += (close - self._mcg_value) / (
                    length * (ratio**4)
                )
        hma_val = self._hma.update(ohlc4)
        if (
            self._mcg_value is None
            or self._prev_mcg is None
            or hma_val is None
            or self._prev_hma is None
            or self._prev_prev_hma is None
        ):
            if hma_val is not None:
                self._prev_prev_hma = self._prev_hma
                self._prev_hma = hma_val
            if self._mcg_value is not None:
                self._prev_mcg = self._mcg_value
            return None
        if not trade:
            self._prev_prev_hma = self._prev_hma
            self._prev_hma = hma_val
            self._prev_mcg = self._mcg_value
            return None

        mcg_rising = self._mcg_value / self._prev_mcg > 1.0
        mcg_falling = self._mcg_value / self._prev_mcg < 1.0
        hma_rising = self._prev_hma <= self._prev_prev_hma and hma_val > self._prev_hma
        hma_falling = self._prev_hma >= self._prev_prev_hma and hma_val < self._prev_hma
        self._prev_prev_hma = self._prev_hma
        self._prev_hma = hma_val
        self._prev_mcg = self._mcg_value
        return {
            "enter_long": hma_rising and mcg_rising,
            "enter_short": hma_falling and mcg_falling,
            "close_long": self._is_long and hma_falling,
            "close_short": self._is_short and hma_rising,
        }

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_state(self) -> None:
        self._is_long = False
        self._is_short = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._arm_bracket(side, price)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hma = _HmaStream(int(self.config.hma_length))
        self._mcg_seed.reset()
        self._mcg_value = None
        self._prev_mcg = None
        self._prev_hma = None
        self._prev_prev_hma = None
        self._clear_state()
        self._exit_pending = False
