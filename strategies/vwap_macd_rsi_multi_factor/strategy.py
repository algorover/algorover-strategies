from __future__ import annotations

from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import VolumeWeightedAveragePrice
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


STRATEGY_SLUG = "vwap-macd-rsi-multi-factor"


class _Ema:
    """Pine-compatible EMA seeded by the first non-null source value."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = value
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _Rsi:
    """Wilder RSI with the same initial averaging convention as Pine RSI."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._previous: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous is None:
            self._previous = close
            return None
        change = close - self._previous
        self._previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return None
            self._average_gain = sum(self._gains) / self.period
            self._average_loss = sum(self._losses) / self.period
        else:
            self._average_gain = (
                self._average_gain * (self.period - 1) + gain
            ) / self.period
            self._average_loss = (
                self._average_loss * (self.period - 1) + loss
            ) / self.period
        if self._average_loss == 0.0:
            self.value = 100.0
        else:
            relative_strength = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)
        return self.value

    def reset(self) -> None:
        self.value = None
        self._previous = None
        self._gains.clear()
        self._losses.clear()
        self._average_gain = None
        self._average_loss = None


def _entry_signal(
    previous_close: float,
    previous_vwap: float,
    close: float,
    vwap: float,
    macd_histogram: float,
    rsi: float,
    rsi_overbought: int,
    rsi_oversold: int,
) -> OrderSide | None:
    """Return the entry side when the original three-factor condition passes."""
    if (
        previous_close <= previous_vwap
        and close > vwap
        and macd_histogram > 0.0
        and rsi < rsi_overbought
    ):
        return OrderSide.BUY
    if (
        previous_close >= previous_vwap
        and close < vwap
        and macd_histogram < 0.0
        and rsi > rsi_oversold
    ):
        return OrderSide.SELL
    return None


def _bar_utc_date(bar: Bar) -> date:
    return datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()


class VwapMacdRsiMultiFactorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 0.5
    stop_loss_pct: PositiveFloat = 0.25
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveInt = 70
    rsi_oversold: PositiveInt = 30
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class VwapMacdRsiMultiFactor(Strategy):
    """Trade close/VWAP crosses confirmed by MACD histogram and RSI.

    VWAP resets at each UTC day boundary, matching Binance daily sessions for
    Pine ``ta.vwap(close)``. Opposite signals reverse the net position. The
    fixed percentage stop and take-profit levels are derived from signal-bar
    close and remain active until the position closes or reverses.

    V3: ``order_fraction`` of initial capital x leverage under the Runtime exposure
    cap; reversals close reduce-only first and open once flat; the stop latches
    reduce-only closes and is rebuilt from the actual average fill after a restart.
    """

    def __init__(self, config: VwapMacdRsiMultiFactorConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.rsi_overbought >= 100:
            raise ValueError("rsi_overbought must be less than 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100.0)")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.vwap = VolumeWeightedAveragePrice()
        self._macd_fast = _Ema(config.macd_fast_length)
        self._macd_slow = _Ema(config.macd_slow_length)
        self._macd_signal = _Ema(config.macd_signal_length)
        self._rsi = _Rsi(config.rsi_length)
        self._session_date: date | None = None
        self._previous_close: float | None = None
        self._previous_vwap: float | None = None
        self._anchor = 0.0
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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        previous_close = self._previous_close
        previous_vwap = self._previous_vwap
        macd_histogram, rsi, vwap = self._update_indicators(bar)
        if self._guard(bar) or self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and self._take_profit_hit(bar, is_long=is_long):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._on_flat()
            return
        if (
            previous_close is None
            or previous_vwap is None
            or macd_histogram is None
            or rsi is None
            or vwap is None
        ):
            return
        side = _entry_signal(
            previous_close,
            previous_vwap,
            close,
            vwap,
            macd_histogram,
            rsi,
            self.config.rsi_overbought,
            self.config.rsi_oversold,
        )
        if side is None:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._reverse(side, close)
            return
        self._open(side, close)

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

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source percent stop from the entry signal close; after a restart it is rebuilt
        from the actual average fill, and a position without a record exits."""
        if self._anchor <= 0.0:
            entry = self._avg_entry()
            if entry is None:
                return True
            self._anchor = entry
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= self._anchor * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= self._anchor * (100.0 + pct)

    def _take_profit_hit(self, bar: Bar, *, is_long: bool) -> bool:
        if self._anchor <= 0.0:
            return False
        pct = float(self.config.take_profit_pct)
        if is_long:
            return bar.high.as_double() * 100.0 >= self._anchor * (100.0 + pct)
        return bar.low.as_double() * 100.0 <= self._anchor * (100.0 - pct)

    def _update_indicators(self, bar: Bar) -> tuple[float | None, float | None, float | None]:
        close = bar.close.as_double()
        bar_date = _bar_utc_date(bar)
        if self._session_date != bar_date:
            self.vwap.reset()
            self._session_date = bar_date
        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        self.vwap.update_raw(close, bar.volume.as_double(), timestamp)
        vwap = self.vwap.value if self.vwap.initialized else None

        fast = self._macd_fast.update(close)
        slow = self._macd_slow.update(close)
        histogram = None
        if fast is not None and slow is not None:
            macd = fast - slow
            signal = self._macd_signal.update(macd)
            if signal is not None:
                histogram = macd - signal
        rsi = self._rsi.update(close)

        self._previous_close = close
        self._previous_vwap = vwap
        return histogram, rsi, vwap

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        """Submit one opening market order sized by the shared V3 contract.

        Stop and take-profit levels anchor on the signal close, as in the source.
        """
        quantity = self._quantity(price)
        if quantity is None:
            return
        self._anchor = price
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

    def _quantity(self, price: float):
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
        self._anchor = 0.0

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.vwap.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._rsi.reset()
        self._session_date = None
        self._previous_close = None
        self._previous_vwap = None
        self._anchor = 0.0
        self._exit_pending = False
        self._deferred_entry = None
