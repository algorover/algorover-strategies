from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta

from nautilus_trader.config import StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class BuyTheDipAtrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    atr_period: int = 15
    stop_atr_multiple: float = 2.0
    take_profit_atr_multiple: float = 1.0
    channel_length: int = 7
    order_quantity: float = 1.0
    warmup_days: int = 17


class BuyTheDipAtr(Strategy):
    """Buy a channel breakdown and exit at fixed ATR distances.

    The signal compares the current close with the lowest low from the preceding
    channel window. ATR is the preceding bar's simple average of true range, as
    specified by the Pine expression ``sma(tr, atr_period)[1]``. Exit levels are
    frozen from the confirmed entry fill and are activated on the next bar close.
    """

    def __init__(self, config: BuyTheDipAtrConfig) -> None:
        super().__init__(config)
        if config.atr_period <= 0:
            raise ValueError("atr_period must be greater than zero")
        if config.channel_length <= 0:
            raise ValueError("channel_length must be greater than zero")
        if config.stop_atr_multiple < 0.0:
            raise ValueError("stop_atr_multiple must be non-negative")
        if config.take_profit_atr_multiple < 0.0:
            raise ValueError("take_profit_atr_multiple must be non-negative")
        if config.order_quantity <= 0.0:
            raise ValueError("order_quantity must be greater than zero")
        if config.warmup_days <= 0:
            raise ValueError("warmup_days must be greater than zero")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._previous_close: float | None = None
        self._true_ranges: deque[float] = deque(maxlen=int(config.atr_period))
        self._previous_lows: deque[float] = deque(maxlen=int(config.channel_length))
        self._current_sma_atr: float | None = None
        self._entry_order_id: ClientOrderId | None = None
        self._pending_bracket: tuple[float, float] | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._advance_values(
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        self._last_price = bar.close.as_double()
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and self._bracket_hit(high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_bracket()

        should_buy, _ = self._advance_values(high=high, low=low, close=close)
        self._activate_pending_bracket()

        if not should_buy or is_long or self._has_pending_orders():
            return
        self._submit_entry()

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.client_order_id != self._entry_order_id:
            return
        self._entry_order_id = None
        if self._current_sma_atr is None:
            return
        entry_price = event.last_px.as_double()
        self._pending_bracket = (
            entry_price - float(self.config.stop_atr_multiple) * self._current_sma_atr,
            entry_price + float(self.config.take_profit_atr_multiple) * self._current_sma_atr,
        )

    def _advance_values(self, *, high: float, low: float, close: float) -> tuple[bool, float | None]:
        """Advance bar state and return ``(buy_signal, prior_bar_sma_atr)``."""
        prior_atr = self._current_sma_atr
        should_buy = (
            len(self._previous_lows) == int(self.config.channel_length)
            and close < min(self._previous_lows)
        )

        if self._previous_close is not None:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
            self._true_ranges.append(true_range)
        self._previous_close = close
        self._previous_lows.append(low)
        self._current_sma_atr = (
            sum(self._true_ranges) / len(self._true_ranges)
            if len(self._true_ranges) == int(self.config.atr_period)
            else None
        )
        return should_buy, prior_atr

    def _activate_pending_bracket(self) -> None:
        if self._pending_bracket is None:
            return
        self._stop_price, self._take_profit_price = self._pending_bracket
        self._pending_bracket = None

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_bracket(self) -> None:
        self._pending_bracket = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self) -> None:
        assert self.instrument is not None
        quantity = self._managed_quantity(self._last_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self._entry_order_id = order.client_order_id
        self.submit_order(order)

    def _managed_quantity(self, price: float):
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
                strategy_slug="buy-the-dip-atr", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="buy-the-dip-atr", instrument_id=str(self.config.instrument_id),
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
        self._previous_close = None
        self._true_ranges.clear()
        self._previous_lows.clear()
        self._current_sma_atr = None
        self._entry_order_id = None
        self._clear_bracket()

        return True
