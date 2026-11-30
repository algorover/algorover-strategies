from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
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


_BARRIER_LEVEL = 50.0


STRATEGY_SLUG = "rsi-mean-reversion"


class RsiMeanReversionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    frequency: PositiveInt = 10
    rsi_frequency: PositiveInt = 40
    buy_zone_distance: PositiveFloat = 5.0
    avg_down_atr_period: PositiveInt = 20
    avg_down_atr_sum: PositiveInt = 3
    use_absolute_rsi_barrier: bool = True
    max_entries: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 3.0
    order_fraction: PositiveFloat = 0.333333333
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


def _signal_values(
    rsi: float,
    rsi_average: float,
    buy_zone_distance: float,
    use_absolute_rsi_barrier: bool,
) -> dict[str, bool]:
    """Return the executable long-entry and soft-close signals."""
    distance = buy_zone_distance / 100.0
    return {
        "buy": rsi < rsi_average * (1.0 - distance),
        "close": rsi > rsi_average
        and (rsi > _BARRIER_LEVEL or not use_absolute_rsi_barrier),
    }


class RsiMeanReversion(Strategy):
    """Long-only RSI mean reversion with up to three ATR-spaced entries.

    FMZ strategy 433951 uses daily bars, Wilder RSI(40), SMA(10) of RSI,
    and a five-percent band below the RSI average for entries. Additional
    entries require price to be below the filled average by the rolling sum
    of three ATR(20) values multiplied by the current entry count. A soft
    close is submitted when RSI is above both its average and the fixed
    50-point barrier. The source short branch is commented out.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (each of the at most
    ``max_entries`` legs is one ``order_fraction`` of initial_capital x leverage, replacing the
    fixed ``order_notional``) with the Runtime exposure snapshot counting filled legs; added a
    ``stop_loss_pct`` stop from the actual average entry with an exit latch (not in the source).
    """

    def __init__(self, config: RsiMeanReversionConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.order_fraction * int(config.max_entries) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_entries exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_frequency),
            ma_type=MovingAverageType.WILDER,
        )
        self._rsi_values: deque[float] = deque(maxlen=int(config.frequency))
        self._previous_close: float | None = None
        self._true_ranges: deque[float] = deque(maxlen=int(config.avg_down_atr_period))
        self._atr_values: deque[float] = deque(maxlen=int(config.avg_down_atr_sum))
        self._atr: float | None = None
        self._entry_order_ids: set[str] = set()
        self._entry_count = 0
        self._entry_quantity = 0.0
        self._average_entry_price = 0.0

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
        if self._risk_exit(bar):
            return
        if signals is None or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if not is_long:
            self._reset_entries()

        if signals["close"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not signals["buy"]:
            return

        close = bar.close.as_double()
        if not is_long:
            self._enter(close)
            return
        if self._entry_count >= int(self.config.max_entries):
            return
        atr_sum = sum(self._atr_values)
        if len(self._atr_values) < int(self.config.avg_down_atr_sum):
            return
        threshold = self._average_entry_price - atr_sum * self._entry_count
        if close < threshold:
            self._enter(close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._update_atr(high, low, close)
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None
        self._rsi_values.append(float(self._rsi.value))
        if len(self._rsi_values) < int(self.config.frequency):
            return None
        rsi_average = sum(self._rsi_values) / len(self._rsi_values)
        if not trade:
            return None
        return _signal_values(
            float(self._rsi.value),
            rsi_average,
            float(self.config.buy_zone_distance),
            self.config.use_absolute_rsi_barrier,
        )

    def _update_atr(self, high: float, low: float, close: float) -> None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        period = int(self.config.avg_down_atr_period)
        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) < period:
                return
            self._atr = sum(self._true_ranges) / period
        else:
            self._atr = (self._atr * (period - 1) + true_range) / period
        self._atr_values.append(self._atr)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self._entry_order_ids.add(str(order.client_order_id))
        self.submit_order(order)

    def _quantity(self, price: float):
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

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def on_order_filled(self, event) -> None:
        order_id = str(event.client_order_id)
        if order_id not in self._entry_order_ids:
            return
        self._entry_order_ids.discard(order_id)
        fill_quantity = event.last_qty.as_double()
        fill_price = event.last_px.as_double()
        total_cost = self._average_entry_price * self._entry_quantity
        self._entry_quantity += fill_quantity
        self._average_entry_price = (
            total_cost + fill_price * fill_quantity
        ) / self._entry_quantity
        self._entry_count += 1

    def _reset_entries(self) -> None:
        self._entry_count = 0
        self._entry_quantity = 0.0
        self._average_entry_price = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._rsi_values.clear()
        self._rsi.reset()
        self._previous_close = None
        self._true_ranges.clear()
        self._atr_values.clear()
        self._atr = None
        self._entry_order_ids.clear()
        self._reset_entries()
