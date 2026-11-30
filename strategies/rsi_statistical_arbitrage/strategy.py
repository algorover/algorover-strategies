from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class WilderAverage:
    """Calculate a Wilder moving average with an arithmetic seed."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("Wilder average length must be positive")
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class FmzRsi:
    """Calculate the Wilder RSI used by the FMZ TA helper."""

    def __init__(self, length: int) -> None:
        self.previous_close: float | None = None
        self.average_gain = WilderAverage(length)
        self.average_loss = WilderAverage(length)

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None
        change = close - self.previous_close
        self.previous_close = close
        gain = self.average_gain.update(max(change, 0.0))
        loss = self.average_loss.update(max(-change, 0.0))
        if gain is None or loss is None:
            return None
        if loss == 0.0:
            return 100.0
        if gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + gain / loss)


class FmzAtr:
    """Calculate Wilder ATR from completed OHLC bars."""

    def __init__(self, length: int) -> None:
        self.previous_close: float | None = None
        self.average = WilderAverage(length)

    def update(self, *, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        return self.average.update(true_range)


class RsiAtrSignal:
    """Return FMZ entry, exit, and ATR values for each completed bar."""

    def __init__(
        self,
        *,
        rsi_period: int,
        atr_period: int,
        minimum_records: int,
        entry_rsi_change: float,
        entry_previous_ceiling: float,
        exit_rsi_level: float,
    ) -> None:
        self.rsi = FmzRsi(rsi_period)
        self.atr = FmzAtr(atr_period)
        self.minimum_records = minimum_records
        self.entry_rsi_change = entry_rsi_change
        self.entry_previous_ceiling = entry_previous_ceiling
        self.exit_rsi_level = exit_rsi_level
        self.records = 0
        self.previous_rsi: float | None = None

    def update(self, *, high: float, low: float, close: float) -> tuple[bool, bool, float | None]:
        """Return `(enter_long, exit_long, atr)` for the current completed bar."""
        self.records += 1
        current_rsi = self.rsi.update(close)
        current_atr = self.atr.update(high=high, low=low, close=close)
        ready = (
            self.records >= self.minimum_records
            and current_rsi is not None
            and self.previous_rsi is not None
            and current_atr is not None
        )
        enter_long = bool(
            ready
            and current_rsi - self.previous_rsi > self.entry_rsi_change
            and self.previous_rsi <= self.entry_previous_ceiling
        )
        exit_long = bool(ready and current_rsi >= self.exit_rsi_level)
        if current_rsi is not None:
            self.previous_rsi = current_rsi
        return enter_long, exit_long, current_atr


@dataclass
class EntryLot:
    """Represent one independently stopped FMZ entry layer."""

    lot_id: int
    quantity: float
    entry_price: float
    stop_price: float


class LotBook:
    """Track FMZ layers and reconcile partial exit fills deterministically."""

    def __init__(self) -> None:
        self.lots: list[EntryLot] = []
        self.next_id = 1

    def add(self, *, quantity: float, entry_price: float, atr: float) -> EntryLot:
        lot = EntryLot(
            lot_id=self.next_id,
            quantity=quantity,
            entry_price=entry_price,
            stop_price=entry_price - atr,
        )
        self.next_id += 1
        self.lots.append(lot)
        return lot

    def stopped_ids(self, close: float) -> tuple[int, ...]:
        return tuple(lot.lot_id for lot in self.lots if close <= lot.stop_price)

    def quantity_for(self, lot_ids: tuple[int, ...]) -> float:
        selected = set(lot_ids)
        return sum(lot.quantity for lot in self.lots if lot.lot_id in selected)

    def reduce(self, lot_ids: tuple[int, ...], quantity: float) -> None:
        """Apply a sell fill to the selected layers in original entry order."""
        selected = set(lot_ids)
        remaining = quantity
        for lot in self.lots:
            if lot.lot_id not in selected or remaining <= 0.0:
                continue
            reduction = min(lot.quantity, remaining)
            lot.quantity -= reduction
            remaining -= reduction
        self.lots = [lot for lot in self.lots if lot.quantity > 1e-12]


class RsiStatisticalArbitrageConfig(StrategyConfig, frozen=True):
    """FMZ 157366 RSI statistical arbitrage configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-MINUTE-LAST-EXTERNAL"
    managed_assets: PositiveFloat = 1.0
    risk_fraction: PositiveFloat = 0.01
    max_positions: PositiveInt = 4
    atr_period: PositiveInt = 20
    rsi_period: PositiveInt = 6
    minimum_records: PositiveInt = 51
    entry_rsi_change: PositiveFloat = 1.0
    entry_previous_ceiling: float = 65.0
    exit_rsi_level: float = 60.0
    add_atr_multiple: PositiveFloat = 0.5
    balance_usage_fraction: PositiveFloat = 0.95
    warmup_days: PositiveInt = 2


class RsiStatisticalArbitrage(Strategy):
    """Migrate FMZ 157366 long-only RSI entries, pyramiding, and layer stops."""

    def __init__(self, config: RsiStatisticalArbitrageConfig) -> None:
        super().__init__(config)
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        if config.balance_usage_fraction > 1.0:
            raise ValueError("balance_usage_fraction must not exceed one")
        self.signal_bar_type = config.bar_type
        self.instrument: Instrument | None = None
        self.signal = self._new_signal()
        self.lot_book = LotBook()
        self.pending_entry_atr: float | None = None
        self.pending_exit_ids: tuple[int, ...] = ()
        self.exit_after_entry = False

    def _new_signal(self) -> RsiAtrSignal:
        return RsiAtrSignal(
            rsi_period=self.config.rsi_period,
            atr_period=self.config.atr_period,
            minimum_records=self.config.minimum_records,
            entry_rsi_change=self.config.entry_rsi_change,
            entry_previous_ceiling=self.config.entry_previous_ceiling,
            exit_rsi_level=self.config.exit_rsi_level,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        enter_long, exit_long, atr = self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
        )
        if not allow_orders or atr is None or self._has_pending_orders():
            return

        # FMZ evaluates a new entry or add before stops and the RSI exit.
        if not self.lot_book.lots and enter_long:
            self._submit_entry(close=close, atr=atr, exit_after_fill=exit_long)
            return
        if self.lot_book.lots and len(self.lot_book.lots) < self.config.max_positions:
            last_entry = self.lot_book.lots[-1].entry_price
            if close - last_entry >= self.config.add_atr_multiple * atr:
                self._submit_entry(close=close, atr=atr, exit_after_fill=exit_long)
                return

        stopped_ids = self.lot_book.stopped_ids(close)
        if stopped_ids:
            self._submit_exit(stopped_ids)
        elif exit_long and self.lot_book.lots:
            self._submit_exit(tuple(lot.lot_id for lot in self.lot_book.lots))

    def _position_unit(self, *, close: float, atr: float) -> float:
        risk_unit = self.config.managed_assets * self.config.risk_fraction / atr
        assert self.instrument is not None
        account = self.portfolio.account(self.config.instrument_id.venue)
        if account is None:
            return risk_unit
        free_balance = account.balance_free(self.instrument.quote_currency)
        if free_balance is None:
            return risk_unit
        balance_cap = free_balance.as_double() / close * self.config.balance_usage_fraction
        return min(risk_unit, balance_cap)

    def _submit_entry(self, *, close: float, atr: float, exit_after_fill: bool) -> None:
        assert self.instrument is not None
        raw_quantity = self._position_unit(close=close, atr=atr)
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated order quantity is below the instrument minimum: {raw_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.pending_entry_atr = atr
        self.exit_after_entry = exit_after_fill
        self.submit_order(order)

    def _submit_exit(self, lot_ids: tuple[int, ...]) -> None:
        assert self.instrument is not None
        raw_quantity = self.lot_book.quantity_for(lot_ids)
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Exit quantity is below the instrument minimum: {raw_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
        )
        self.pending_exit_ids = lot_ids
        self.submit_order(order)

    def on_order_filled(self, event) -> None:
        quantity = event.last_qty.as_double()
        if event.order_side == OrderSide.BUY and self.pending_entry_atr is not None:
            self.lot_book.add(
                quantity=quantity,
                entry_price=event.last_px.as_double(),
                atr=self.pending_entry_atr,
            )
            self.pending_entry_atr = None
            if self.exit_after_entry:
                self.exit_after_entry = False
                self._submit_exit(tuple(lot.lot_id for lot in self.lot_book.lots))
        elif event.order_side == OrderSide.SELL and self.pending_exit_ids:
            self.lot_book.reduce(self.pending_exit_ids, quantity)
            if self.lot_book.quantity_for(self.pending_exit_ids) <= 1e-12:
                self.pending_exit_ids = ()

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self.lot_book = LotBook()
        self.pending_entry_atr = None
        self.pending_exit_ids = ()
        self.exit_after_entry = False
