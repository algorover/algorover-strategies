from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-sma-tii-crossover"


def average_entry_stop_breached(*, average_entry: float, low: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar low crossed the fixed stop below the actual long fill."""
    return low * 100.0 <= average_entry * (100.0 - round(stop_loss_pct * 100.0, 10))


class EmaSmaTiiCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 5
    sma_length: PositiveInt = 20
    tii_major_length: PositiveInt = 60
    tii_minor_length: PositiveInt = 30
    take_profit_pct: PositiveFloat = 0.05
    stop_loss_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 8
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaSmaTiiCrossover(Strategy):
    """Long EMA/SMA crossover confirmed by a positive and rising TII.

    This ports FMZ strategy 440813 on two-hour close bars. A long entry occurs
    when EMA(5) crosses above SMA(20) while TII is positive and no lower than
    its preceding value. An open long closes at a five-percent gain or loss
    measured from the latest qualifying entry signal close. A fixed stop of
    ``stop_loss_pct`` below the actual average fill, checked on completed bar
    lows, bounds the loss even when the signal anchor has moved or was lost
    on restart.
    """

    def __init__(self, config: EmaSmaTiiCrossoverConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.take_profit_pct >= 1.0:
            raise ValueError("take_profit_pct must be less than 1")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be in [0.0001, 1)")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._tii_major_sma = SimpleMovingAverage(int(config.tii_major_length))
        self._tii_window: deque[tuple[float, float | None]] = deque(
            maxlen=int(config.tii_minor_length),
        )
        self._previous_ema: float | None = None
        self._previous_sma: float | None = None
        self._previous_tii: float | None = None
        self._entry_price: float | None = None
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
            self._advance_signal(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        buy_signal = self._advance_signal(close)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if buy_signal:
            # Pine updates this anchor even when an existing long blocks pyramiding.
            self._entry_price = close

        # The fill-anchored stop runs before the pending-order check and also
        # protects a position recovered after a restart without a signal anchor.
        if self._exit_pending or (is_long and self._average_stop_breached(bar.low.as_double())):
            self._latch_risk_exit(is_long)
            return

        if self._has_pending():
            return

        if buy_signal and not is_long:
            self._enter(close)

        if is_long and self._exit_due(close):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance_signal(self, close: float) -> bool:
        """Advance indicators and return the source-equivalent entry condition."""
        self._ema.update_raw(close)
        self._sma.update_raw(close)
        self._tii_major_sma.update_raw(close)

        major_value = (
            float(self._tii_major_sma.value) if self._tii_major_sma.initialized else None
        )
        self._tii_window.append((close, major_value))
        tii = self._current_tii()

        ema_value = float(self._ema.value) if self._ema.initialized else None
        sma_value = float(self._sma.value) if self._sma.initialized else None
        crossed_up = bool(
            ema_value is not None
            and sma_value is not None
            and self._previous_ema is not None
            and self._previous_sma is not None
            and ema_value > sma_value
            and self._previous_ema <= self._previous_sma
        )
        confirmed = bool(
            tii is not None
            and self._previous_tii is not None
            and tii > 0.0
            and tii >= self._previous_tii
        )

        self._previous_ema = ema_value
        self._previous_sma = sma_value
        self._previous_tii = tii
        return crossed_up and confirmed

    def _current_tii(self) -> float | None:
        """Calculate Pine's minor-window sums, substituting zero for missing SMA."""
        positive_sum = 0.0
        negative_sum = 0.0
        for price, average in self._tii_window:
            avg = 0.0 if average is None else average
            if price > avg:
                positive_sum += price - avg
            else:
                negative_sum += avg - price
        total = positive_sum + negative_sum
        if total == 0.0:
            return None
        return 100.0 * positive_sum / total

    def _exit_due(self, close: float) -> bool:
        if self._entry_price is None or self._entry_price == 0.0:
            return False
        price_change = close / self._entry_price - 1.0
        return bool(
            price_change >= self.config.take_profit_pct
            or price_change <= -self.config.stop_loss_pct
        )

    def _average_stop_breached(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return False
        return average_entry_stop_breached(
            average_entry=float(positions[0].avg_px_open),
            low=low,
            stop_loss_pct=self.config.stop_loss_pct,
        )

    def _latch_risk_exit(self, is_long: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                    reduce_only=False,
                ),
            )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self._ema.reset()
        self._sma.reset()
        self._tii_major_sma.reset()
        self._tii_window.clear()
        self._previous_ema = None
        self._previous_sma = None
        self._previous_tii = None
        self._entry_price = None
        self._exit_pending = False
