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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "net-volume-oscillator-trend-flip"


class _WeightedMovingAverage:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._values: list[float] = []
        self._weight_sum = period * (period + 1) / 2

    def update(self, price: float) -> None:
        self._values.append(price)
        if len(self._values) > self.period:
            self._values.pop(0)
        if len(self._values) == self.period:
            self.value = sum(
                weight * item for weight, item in enumerate(self._values, start=1)
            ) / self._weight_sum

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self.value = None
        self._values.clear()


class NetVolumeOscillatorTrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 21
    ema_overlay_length: PositiveInt = 9
    oscillator_multiplier: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class NetVolumeOscillatorTrendFlip(Strategy):
    """Net volume oscillator stance flip with percent brackets.

    FMZ index 4208 (Multi-Moving-Average-Net-Volume-Oscillator-Trend-Reversal-Trading-Strategy.md).
    Long when WMA-smoothed net-volume oscillator is above its EMA overlay; short when
    below; close on opposite stance. Brackets at 1% stop and 2% take-profit from entry.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A stance change against an open position closes reduce-only
    first and opens the new side only in ``on_position_closed`` once flat with nothing
    pending. The source 1% stop / 2% target are kept; after a restart they are rebuilt from
    the actual average entry, and a net position without a strategy position record is
    closed. Bracket exits latch until flat with nothing pending.
    """

    def __init__(self, config: NetVolumeOscillatorTrendFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._wma = _WeightedMovingAverage(int(config.ma_length))
        self._overlay = ExponentialMovingAverage(int(config.ema_overlay_length))
        self._prev_close: float | None = None
        self._vol_stop = 0.0
        self._take_profit = 0.0
        self._entry_price = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        signals = self._advance(bar, trade=True)

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        need_close = (signals["exit_long"] and is_long) or (signals["exit_short"] and is_short)
        if need_close:
            is_long = is_short = False
        side = None
        if signals["long"] and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        if side is None:
            if need_close:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_bracket()
        elif need_close or is_long or is_short:
            # Close first; the entry opens only once the account is flat.
            self._clear_bracket()
            self._flip(side, close)
        else:
            self._enter(side, close)

    def _daily_net_oscillator(self, bar: Bar) -> float | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        if prev_close is None:
            return None
        price_range = high - low
        multiplier = (close - low) / price_range if price_range > 0.0 else 0.5
        if close > prev_close:
            effective_up = volume * multiplier
            effective_down = volume * (1.0 - multiplier)
        elif close < prev_close:
            effective_up = volume * multiplier
            effective_down = volume * (1.0 - multiplier)
        else:
            effective_up = 0.0
            effective_down = 0.0
        net_volume = effective_up - effective_down
        return (net_volume / volume) * 100.0 if volume > 0.0 else 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        daily = self._daily_net_oscillator(bar)
        close = bar.close.as_double()
        self._prev_close = close
        if daily is None:
            return None
        self._wma.update(daily * float(self.config.oscillator_multiplier))
        if not self._wma.initialized or self._wma.value is None:
            return None
        oscillator = float(self._wma.value)
        self._overlay.update_raw(oscillator)
        if not self._overlay.initialized:
            return None
        overlay = float(self._overlay.value)
        long_sig = oscillator > overlay
        short_sig = oscillator < overlay
        if not trade:
            return None
        return {
            "long": long_sig,
            "short": short_sig,
            "exit_long": oscillator < overlay,
            "exit_short": oscillator > overlay,
        }

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source percent bracket; rebuilt from the actual average entry when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._vol_stop <= 0.0:
            # Restart: rebuild the bracket from the actual average entry.
            self._arm_bracket(float(positions[0].avg_px_open), long=is_long)
        return self._manage_exit(high, low, is_long=is_long)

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

    def _arm_bracket(self, entry: float, *, long: bool) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        self._entry_price = entry
        if long:
            self._vol_stop = entry * (1.0 - sl)
            self._take_profit = entry * (1.0 + tp)
        else:
            self._vol_stop = entry * (1.0 + sl)
            self._take_profit = entry * (1.0 - tp)

    def _manage_exit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._vol_stop <= 0.0:
            return False
        if is_long:
            return low <= self._vol_stop or high >= self._take_profit
        return high >= self._vol_stop or low <= self._take_profit

    def _clear_bracket(self) -> None:
        self._vol_stop = 0.0
        self._take_profit = 0.0
        self._entry_price = 0.0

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
        self._arm_bracket(price, long=side == OrderSide.BUY)
        return True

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
        self._wma.reset()
        self._overlay.reset()
        self._prev_close = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
