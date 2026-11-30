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


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class _BollingerBands:
    def __init__(self, length: int, mult: float) -> None:
        self._length = length
        self._mult = mult
        self._values: deque[float] = deque(maxlen=length)
        self.upper: float | None = None
        self.lower: float | None = None

    def update(self, price: float) -> bool:
        self._values.append(price)
        if len(self._values) < self._length:
            return False
        vals = list(self._values)
        basis = sum(vals) / self._length
        variance = sum((x - basis) ** 2 for x in vals) / self._length
        stdev = variance**0.5
        self.upper = basis + self._mult * stdev
        self.lower = basis - self._mult * stdev
        return True

    @property
    def initialized(self) -> bool:
        return self.upper is not None and self.lower is not None

    def reset(self) -> None:
        self._values.clear()
        self.upper = None
        self.lower = None


class _WickSuperTrend:
    """Pine custom SuperTrend with optional wick prices (FMZ 4180)."""

    def __init__(self, atr_period: int, atr_mult: float, *, use_wicks: bool) -> None:
        self._atr = _WilderAtr(atr_period)
        self._mult = atr_mult
        self._use_wicks = use_wicks
        self.direction = 1
        self._prev_long_stop = 0.0
        self._prev_short_stop = 0.0
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._ready = False

    def update(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
    ) -> tuple[bool, bool]:
        atr_val = self._atr.update(high, low, close)
        if atr_val is None:
            return False, False
        src = (high + low) / 2.0
        st_atr = self._mult * atr_val
        long_stop = src - st_atr
        short_stop = src + st_atr
        long_stop_prev = self._prev_long_stop if self._ready else long_stop
        short_stop_prev = self._prev_short_stop if self._ready else short_stop
        st_high_price = high if self._use_wicks else close
        st_low_price = low if self._use_wicks else close
        doji = open_ == close == low == high
        if long_stop > 0:
            if doji:
                long_stop = long_stop_prev
            elif self._prev_low is not None and self._prev_low > long_stop_prev:
                long_stop = max(long_stop, long_stop_prev)
        else:
            long_stop = long_stop_prev
        if short_stop > 0:
            if doji:
                short_stop = short_stop_prev
            elif self._prev_high is not None and self._prev_high < short_stop_prev:
                short_stop = min(short_stop, short_stop_prev)
        else:
            short_stop = short_stop_prev
        prev_dir = self.direction
        if prev_dir == -1 and st_high_price > short_stop_prev:
            self.direction = 1
        elif prev_dir == 1 and st_low_price < long_stop_prev:
            self.direction = -1
        buy_signal = self.direction == 1 and prev_dir == -1
        sell_signal = self.direction == -1 and prev_dir == 1
        self._prev_long_stop = long_stop
        self._prev_short_stop = short_stop
        self._prev_high = high
        self._prev_low = low
        self._ready = True
        return buy_signal, sell_signal

    @property
    def initialized(self) -> bool:
        return self._ready

    def reset(self) -> None:
        self.__init__(self._atr._length, self._mult, use_wicks=self._use_wicks)


class BbSupertrendBandExitFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    st_atr_period: PositiveInt = 22
    st_atr_mult: PositiveFloat = 3.0
    st_use_wicks: bool = True
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BbSupertrendBandExitFlip(Strategy):
    """SuperTrend direction flip entries with Bollinger band exits.

    FMZ index 4180. Enter long on SuperTrend bullish flip (close short first);
    enter short on bearish flip (close long first). Exit long at upper BB and
    short at lower BB. Source ``period: 2d`` unsupported on Binance →
    ``1-DAY-LAST-EXTERNAL`` (same bar count, wider calendar window).

  2026-08-18: same-bar order — SuperTrend flip entries before BB exits (Pine).
    """

    def __init__(self, config: BbSupertrendBandExitFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bb = _BollingerBands(int(config.bb_length), float(config.bb_mult))
        self._supertrend = _WickSuperTrend(
            int(config.st_atr_period),
            float(config.st_atr_mult),
            use_wicks=bool(config.st_use_wicks),
        )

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
        buy_sig, sell_sig, bb_exit_long, bb_exit_short = signals
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        average_open_price = self._average_open_price()
        if is_long and average_open_price is not None:
            stop_price = average_open_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            if bar.low.as_double() <= stop_price:
                self.close_all_positions(trade_id, reduce_only=True)
                return
        if is_short and average_open_price is not None:
            stop_price = average_open_price * (1.0 + float(self.config.stop_loss_pct) / 100.0)
            if bar.high.as_double() >= stop_price:
                self.close_all_positions(trade_id, reduce_only=True)
                return
        if self._has_pending():
            return
        # Pine processes SuperTrend flips before Bollinger band exits on the same bar.
        if buy_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                is_short = False
            if self._enter(OrderSide.BUY, close):
                is_long = True
        elif sell_sig and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                is_long = False
            if self._enter(OrderSide.SELL, close):
                is_short = True
        if bb_exit_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
        if bb_exit_short and is_short:
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._bb.update(close)
        buy_sig = sell_sig = False
        if trade:
            buy_sig, sell_sig = self._supertrend.update(open_, high, low, close)
        else:
            self._supertrend.update(open_, high, low, close)
        if not (self._bb.initialized and self._supertrend.initialized):
            return None
        bb_exit_long = trade and close >= float(self._bb.upper)  # type: ignore[arg-type]
        bb_exit_short = trade and close <= float(self._bb.lower)  # type: ignore[arg-type]
        if not trade:
            return False, False, False, False
        return buy_sig, sell_sig, bb_exit_long, bb_exit_short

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
        return True

    def _average_open_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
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
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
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
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-supertrend-band-exit-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-supertrend-band-exit-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "current_equity": current_equity,
                "current_gross_exposure": current_gross_exposure,
                "reserved_open_order_exposure": reserved_open_order_exposure,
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
        self._bb.reset()
        self._supertrend.reset()
