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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def pine_linreg(values: list[float], offset: int = 0) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    if n == 1:
        return values[0]
    sum_x = sum(range(n))
    sum_y = sum(values)
    sum_xy = sum(i * y for i, y in enumerate(values))
    sum_x2 = sum(i * i for i in range(n))
    denom = n * sum_x2 - sum_x * sum_x
    slope = 0.0 if denom == 0.0 else (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    return intercept + slope * ((n - 1) - offset)


class BluewaveMfiSqueezeBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bluewave_length: PositiveInt = 20
    mfi_length: PositiveInt = 58
    long_stop_pct: PositiveFloat = 50.0
    long_take_pct: PositiveFloat = 50.0
    short_stop_pct: PositiveFloat = 50.0
    short_take_pct: PositiveFloat = 50.0
    enable_long: bool = True
    enable_short: bool = True
    warmup_days: PositiveInt = 90


class BluewaveMfiSqueezeBracketFlip(Strategy):
    """LazyBear BlueWave zero cross plus CryptoFace MFI with percent brackets.

    FMZ index 5582 (Momentum-Squeeze-Strategy.md). Pine: ``crossover(BlueWave,0) and
    mfi>0`` long with 50% SL/TP; ``crossunder(BlueWave,0) and mfi<0`` short symmetric;
    opposite signal closes open leg. BlueWave is ``linreg(close-avg(avg(h,l),sma),20,0)``.
    Custom MFI uses 58-bar volume-weighted RSI scaled ``(mf-50)*3``. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BluewaveMfiSqueezeBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bw = int(config.bluewave_length)
        self._highs: deque[float] = deque(maxlen=bw)
        self._lows: deque[float] = deque(maxlen=bw)
        self._closes: deque[float] = deque(maxlen=bw)
        self._linreg_inputs: deque[float] = deque(maxlen=bw)
        self._bluewave: float | None = None
        self._prev_bluewave: float | None = None
        ml = int(config.mfi_length)
        self._mfi_upper: deque[float] = deque(maxlen=ml)
        self._mfi_lower: deque[float] = deque(maxlen=ml)
        self._prev_hlc3: float | None = None
        self._mfi: float | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy_sig, sell_sig = self._advance(bar, trade=True)
        iid = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)

        if is_long or is_short:
            hit = False
            if is_long:
                hit = (self._stop_price > 0.0 and low <= self._stop_price) or (
                    self._take_profit_price > 0.0 and high >= self._take_profit_price
                )
            else:
                hit = (self._stop_price > 0.0 and high >= self._stop_price) or (
                    self._take_profit_price > 0.0 and low <= self._take_profit_price
                )
            if hit:
                self.close_all_positions(iid, reduce_only=True)
                self._clear_bracket()
                is_long = is_short = False

        if self._has_pending():
            return

        if buy_sig and bool(self.config.enable_long):
            if is_short:
                self.close_all_positions(iid, reduce_only=True)
                self._clear_bracket()
            if not self.portfolio.is_net_long(iid):
                if self._enter(OrderSide.BUY, close):
                    self._arm_bracket(close, long=True)
        elif sell_sig and bool(self.config.enable_short):
            if is_long:
                self.close_all_positions(iid, reduce_only=True)
                self._clear_bracket()
            if not self.portfolio.is_net_short(iid):
                if self._enter(OrderSide.SELL, close):
                    self._arm_bracket(close, long=False)
        elif sell_sig and is_long:
            self.close_all_positions(iid, reduce_only=True)
            self._clear_bracket()
        elif buy_sig and is_short:
            self.close_all_positions(iid, reduce_only=True)
            self._clear_bracket()

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        del trade
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hlc3 = (high + low + close) / 3.0
        prev_bw = self._prev_bluewave
        prev_hlc3 = self._prev_hlc3
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._highs) == int(self.config.bluewave_length):
            hh = max(self._highs)
            ll = min(self._lows)
            mid = (hh + ll) / 2.0
            sma_c = sum(self._closes) / len(self._closes)
            basis = (mid + sma_c) / 2.0
            self._linreg_inputs.append(close - basis)
            if len(self._linreg_inputs) == int(self.config.bluewave_length):
                self._prev_bluewave = self._bluewave
                self._bluewave = pine_linreg(list(self._linreg_inputs), offset=0)
        if prev_hlc3 is not None:
            change = hlc3 - prev_hlc3
            upper = volume * hlc3 if change > 0.0 else 0.0
            lower = volume * hlc3 if change < 0.0 else 0.0
            self._mfi_upper.append(upper)
            self._mfi_lower.append(lower)
            if len(self._mfi_upper) == int(self.config.mfi_length):
                up_sum = sum(self._mfi_upper)
                lo_sum = sum(self._mfi_lower)
                if lo_sum == 0.0:
                    mf = 100.0
                elif up_sum == 0.0:
                    mf = 0.0
                else:
                    mf = 100.0 - (100.0 / (1.0 + up_sum / lo_sum))
                self._mfi = (mf - 50.0) * 3.0
        self._prev_hlc3 = hlc3
        buy_sig = sell_sig = False
        if (
            prev_bw is not None
            and self._bluewave is not None
            and self._mfi is not None
        ):
            bw = self._bluewave
            buy_sig = _crossed_over(prev_bw, 0.0, bw, 0.0) and self._mfi > 0.0
            sell_sig = _crossed_under(prev_bw, 0.0, bw, 0.0) and self._mfi < 0.0
        return buy_sig, sell_sig

    def _arm_bracket(self, entry: float, *, long: bool) -> None:
        if long:
            stop_pct = float(self.config.long_stop_pct) / 100.0
            take_pct = float(self.config.long_take_pct) / 100.0
            self._stop_price = entry * (1.0 - stop_pct)
            self._take_profit_price = entry * (1.0 + take_pct)
        else:
            stop_pct = float(self.config.short_stop_pct) / 100.0
            take_pct = float(self.config.short_take_pct) / 100.0
            self._stop_price = entry * (1.0 + stop_pct)
            self._take_profit_price = entry * (1.0 - take_pct)

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage,
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            qty = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=qty.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bluewave-mfi-squeeze-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bluewave-mfi-squeeze-bracket-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "current_equity": equity,
                "current_gross_exposure": gross,
                "reserved_open_order_exposure": reserved,
                "target_notional": decision.target_notional,
                "quantity": qty.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return qty

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._linreg_inputs.clear()
        self._bluewave = None
        self._prev_bluewave = None
        self._mfi_upper.clear()
        self._mfi_lower.clear()
        self._prev_hlc3 = None
        self._mfi = None
        self._clear_bracket()
