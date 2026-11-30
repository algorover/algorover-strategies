from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _sma(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return sum(window) / length


def _pstdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


class BbPctRsiMfiFadeConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    bb_mult: PositiveFloat = 2.0
    bb_stdev_length: PositiveInt = 50
    allow_long: bool = True
    allow_short: bool = False
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 120
    warmup_days: PositiveInt = 90


class BbPctRsiMfiFade(Strategy):
    """BB bands on RSI with candle-color fade entries.

    FMZ index 3349 (BB-Percentage-Index-Trend-Fading-Strategy.md). Executable Pine
    (DrawRSI=true): ``bb_s = rsi(hlc3, 14)``; BB basis ``sma(bb_s, 14)`` and
    ``mult * stdev(bb_s, 50)``; long when ``bb_s < lower and close < open``; short when
    ``bb_s > upper and close > open`` (``needshort`` default false). Exit when no entry
    signal and (long with ``close > open`` or short with ``close < open``). Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. MFI branch omitted (Pine default off).
    Managed ``order_fraction`` replaces Pine percent-of-equity lot sizing. An 8% adverse
    completed-bar close and a 120-bar maximum hold provide bounded risk exits by default.
    """

    def __init__(self, config: BbPctRsiMfiFadeConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hist = int(config.bb_stdev_length) + int(config.rsi_length) + 10
        self._hlc3: deque[float] = deque(maxlen=hist)
        self._rsi_series: deque[float] = deque(maxlen=hist)
        self._rsi_gains: deque[float] = deque(maxlen=int(config.rsi_length) + 2)
        self._rsi_losses: deque[float] = deque(maxlen=int(config.rsi_length) + 2)
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._rsi_count = 0
        self._bars_in_position = 0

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
        if signals is None:
            return

        long_entry, short_entry = signals
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        bearish = close < open_
        bullish = close > open_
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._bars_in_position += 1
            if self._risk_exit_hit(
                close,
                entry_price=self._average_entry_price(),
                is_long=is_long,
                is_short=is_short,
            ):
                if not self._has_pending():
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._reset_trade()
                return
        elif self._bars_in_position > 0:
            self._reset_trade()
        exit_all = (not long_entry and not short_entry) and (
            (is_long and bullish) or (is_short and bearish)
        )

        if long_entry:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if self.config.allow_long and not self.portfolio.is_net_long(self.config.instrument_id):
                if not self._has_pending():
                    self._enter(OrderSide.BUY, close)
            return

        if short_entry:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if self.config.allow_short and not self.portfolio.is_net_short(self.config.instrument_id):
                if not self._has_pending():
                    self._enter(OrderSide.SELL, close)
            return

        if exit_all and (is_long or is_short) and not self._has_pending():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_trade()

    def _update_rsi(self, hlc3: float) -> float | None:
        if len(self._hlc3) == 0:
            self._hlc3.append(hlc3)
            return None
        prev = self._hlc3[-1]
        self._hlc3.append(hlc3)
        change = hlc3 - prev
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        length = int(self.config.rsi_length)

        if self._rsi_count < length:
            self._rsi_gains.append(gain)
            self._rsi_losses.append(loss)
            self._rsi_count += 1
            if self._rsi_count < length:
                return None
            self._avg_gain = sum(self._rsi_gains) / length
            self._avg_loss = sum(self._rsi_losses) / length
        else:
            self._avg_gain = (self._avg_gain * (length - 1) + gain) / length
            self._avg_loss = (self._avg_loss * (length - 1) + loss) / length

        if self._avg_loss == 0.0:
            rsi = 100.0 if self._avg_gain > 0.0 else 0.0
        elif self._avg_gain == 0.0:
            rsi = 0.0
        else:
            rs = self._avg_gain / self._avg_loss
            rsi = 100.0 - (100.0 / (1.0 + rs))
        self._rsi_series.append(rsi)
        return rsi

    def _bb_on_rsi(self) -> tuple[float, float, float] | None:
        length = int(self.config.rsi_length)
        stdev_len = int(self.config.bb_stdev_length)
        if len(self._rsi_series) < stdev_len:
            return None
        basis = _sma(self._rsi_series, length)
        dev = _pstdev(self._rsi_series, stdev_len)
        if basis is None or dev is None:
            return None
        band_dev = float(self.config.bb_mult) * dev
        return basis, basis + band_dev, basis - band_dev

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool] | None:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        hlc3 = (high + low + close) / 3.0

        rsi = self._update_rsi(hlc3)
        bands = self._bb_on_rsi()
        if rsi is None or bands is None:
            return None

        _, upper, lower = bands
        bearish = close < open_
        bullish = close > open_
        long_entry = rsi < lower and bearish
        short_entry = rsi > upper and bullish

        if not trade:
            return None
        return long_entry, short_entry

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
            self._bars_in_position = 0

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _risk_exit_hit(
        self,
        close: float,
        *,
        entry_price: float | None,
        is_long: bool,
        is_short: bool,
    ) -> bool:
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        stop_hit = entry_price is not None and (
            (is_long and close <= entry_price * (1.0 - stop_fraction))
            or (is_short and close >= entry_price * (1.0 + stop_fraction))
        )
        return stop_hit or self._bars_in_position >= int(self.config.max_hold_bars)

    def _reset_trade(self) -> None:
        self._bars_in_position = 0

    def _qty(self, price: float):
        # Opening orders use current equity plus filled and reserved exposure; exits use the actual position.
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-pct-rsi-mfi-fade",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-pct-rsi-mfi-fade",
            instrument_id=str(self.config.instrument_id),
            context={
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
        self._hlc3.clear()
        self._rsi_series.clear()
        self._rsi_gains.clear()
        self._rsi_losses.clear()
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._rsi_count = 0
        self._reset_trade()
