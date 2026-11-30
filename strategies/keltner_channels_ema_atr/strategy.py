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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "keltner-channels-ema-atr"


class KeltnerChannelsEmaAtrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Keltner Channels EMA ATR strategy.

    The legacy 10% ``allocation_pct`` of account equity is replaced by managed
    sizing: ``initial_capital * leverage * order_fraction`` opening notional.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 21
    atr_multiplier: PositiveFloat = 2.0
    atr_length: PositiveInt = 13
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.10
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class KeltnerChannelsEmaAtr(Strategy):
    """Buy below the lower Keltner band and exit above the upper band.

    The source evaluates both conditions after a bar closes. Entry compares
    that bar's close with its lower band, while exit compares its open with
    its upper band. Orders use managed capital-fraction sizing. The source has
    no stop; an added ``stop_loss_pct`` stop from the actual average fill
    latches a reduce-only exit until the account is flat with no pending orders.
    """

    def __init__(self, config: KeltnerChannelsEmaAtrConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_seed: deque[float] = deque(maxlen=config.ema_length)
        self._atr_seed: deque[float] = deque(maxlen=config.atr_length)
        self._ema_value: float | None = None
        self._atr_value: float | None = None
        self._previous_close: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(
                open_price=data.open.as_double(),
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        entry_signal, exit_signal, _, _ = self._advance(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        # Risk exit runs before the pending-order check.
        if self._exit_pending or (is_long and self._stop_breached(bar.low.as_double())):
            self._latch_risk_exit(is_long)
            return
        if self._has_pending():
            return

        if is_long and exit_signal:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not is_long and entry_signal and not exit_signal:
            self._enter_long(bar.close.as_double())

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _stop_breached(self, low: float) -> bool:
        """Return whether the completed bar traded through the stop from the actual fill."""
        entry = self._average_entry()
        if entry is None:
            # Position reported without an average entry: fail safe to exit.
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_risk_exit(self, is_long: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _advance(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> tuple[bool, bool, float | None, float | None]:
        """Advance indicators and return entry, exit, upper, and lower values."""
        ema = self._update_ema(close)
        true_range = self._true_range(high, low, close)
        atr = self._update_atr(true_range)
        self._previous_close = close
        if ema is None or atr is None:
            return False, False, None, None
        upper = ema + self.config.atr_multiplier * atr
        lower = ema - self.config.atr_multiplier * atr
        return close < lower, open_price > upper, upper, lower

    def _update_ema(self, value: float) -> float | None:
        """Match Pine EMA initialization with an SMA seed."""
        if self._ema_value is None:
            self._ema_seed.append(value)
            if len(self._ema_seed) < self.config.ema_length:
                return None
            self._ema_value = sum(self._ema_seed) / self.config.ema_length
            return self._ema_value
        alpha = 2.0 / (self.config.ema_length + 1.0)
        self._ema_value = alpha * value + (1.0 - alpha) * self._ema_value
        return self._ema_value

    def _true_range(self, high: float, low: float, close: float) -> float:
        """Return Pine true range, using high minus low on the first bar."""
        if self._previous_close is None:
            return high - low
        return max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )

    def _update_atr(self, true_range: float) -> float | None:
        """Match Pine ATR by applying an RMA to true range."""
        if self._atr_value is None:
            self._atr_seed.append(true_range)
            if len(self._atr_seed) < self.config.atr_length:
                return None
            self._atr_value = sum(self._atr_seed) / self.config.atr_length
            return self._atr_value
        alpha = 1.0 / self.config.atr_length
        self._atr_value = alpha * true_range + (1.0 - alpha) * self._atr_value
        return self._atr_value

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                reduce_only=False,
            )
        )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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
        self._ema_seed.clear()
        self._atr_seed.clear()
        self._ema_value = None
        self._atr_value = None
        self._previous_close = None
        self._exit_pending = False
