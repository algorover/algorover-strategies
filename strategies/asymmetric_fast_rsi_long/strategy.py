from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _Rma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._sum = 0.0
        self._count = 0
        self.value = 0.0
        self.initialized = False

    def update(self, sample: float) -> None:
        if not self.initialized:
            self._sum += sample
            self._count += 1
            if self._count == self.period:
                self.value = self._sum / self.period
                self.initialized = True
            return
        self.value = (self.value * (self.period - 1) + sample) / self.period

    def reset(self) -> None:
        self.__init__(self.period)


class _AsymmetricFastRsi:
    def __init__(self, up_period: int, down_period: int) -> None:
        self._up = _Rma(up_period)
        self._down = _Rma(down_period)
        self._prev: float | None = None
        self.value = 50.0
        self.initialized = False

    def update(self, close: float) -> None:
        if self._prev is None:
            self._prev = close
            return
        change = close - self._prev
        self._prev = close
        self._up.update(max(change, 0.0))
        self._down.update(max(-change, 0.0))
        if not (self._up.initialized and self._down.initialized):
            return
        self.initialized = True
        if self._down.value == 0.0:
            self.value = 100.0
        elif self._up.value == 0.0:
            self.value = 0.0
        else:
            self.value = 100.0 - (100.0 / (1.0 + self._up.value / self._down.value))

    def reset(self, up_period: int, down_period: int) -> None:
        self.__init__(up_period, down_period)


class AsymmetricFastRsiLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_up_period: PositiveInt = 2
    rsi_down_period: PositiveInt = 9
    rsi_limit: PositiveInt = 30
    rsi_bars: PositiveInt = 1
    body_ema_period: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 20
    warmup_days: PositiveInt = 60


class AsymmetricFastRsiLong(Strategy):
    """Long-only asymmetric fast RSI with EMA body filter.

    FMZ index 4593 — 快速震荡RSI交易策略Fast-Oscillating-RSI-Trading-Strategy.md
    (Noro FRSI v1.22). Fast RSI uses RMA(gain, 2) and RMA(loss, 9). Long on a
    red bar when the oscillator stays below 30 for ``rsi_bars``, body exceeds
    EMA(body)/4, and the internal stance flag is flat. Exit on a green bar when
    RSI is above 30 and body exceeds EMA(body)/2. The computed short branch is
    never wired to ``strategy.entry``. Date inputs exist but are not used by
    entries. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: AsymmetricFastRsiLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _AsymmetricFastRsi(int(config.rsi_up_period), int(config.rsi_down_period))
        self._body_ema = ExponentialMovingAverage(int(config.body_ema_period))
        self._oversold: deque[int] = deque(maxlen=int(config.rsi_bars))
        self._stance_open = False
        self._entry_price = 0.0
        self._hold_bars = 0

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
        long_sig, exit_sig = self._advance(bar, trade=True)
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)

        if exit_sig and (is_long or self._stance_open):
            self.close_all_positions(trade_id, reduce_only=True)
            self._stance_open = False
            self._clear_risk_state()
            is_long = False

        if self._flatten_if_risk_exit(close, is_long=is_long):
            return

        if self._has_pending():
            return
        if long_sig and not self._stance_open and not is_long:
            self._enter(OrderSide.BUY, close)
            self._stance_open = True

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        self._rsi.update(close)
        body = abs(close - open_px)
        self._body_ema.update_raw(body)
        if not (self._rsi.initialized and self._body_ema.initialized):
            return False, False
        dnlimit = float(self.config.rsi_limit)
        self._oversold.append(1 if self._rsi.value < dnlimit else 0)
        if not trade:
            return False, False
        bar_dir = 1 if close > open_px else (-1 if close < open_px else 0)
        dnrsi = len(self._oversold) >= int(self.config.rsi_bars) and all(self._oversold)
        emabody = float(self._body_ema.value)
        long_sig = (
            bar_dir == -1
            and (not self._stance_open)
            and dnrsi
            and body > emabody / 4.0
        )
        exit_sig = bar_dir == 1 and self._rsi.value > dnlimit and body > emabody / 2.0
        return long_sig, exit_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)
        self._hold_bars = 0

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0
        self._hold_bars = 0

    def _risk_exit(self, close: float) -> bool:
        if self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        stop_hit = close <= self._entry_price * (1.0 - stop_ratio)
        return stop_hit or self._hold_bars >= int(self.config.max_hold_bars)

    def _flatten_if_risk_exit(self, close: float, *, is_long: bool) -> bool:
        if not (is_long or self._stance_open):
            return False
        self._hold_bars += 1
        if not self._risk_exit(close):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._stance_open = False
        self._clear_risk_state()
        return True

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._mark_entry(price)

    def _qty(self, price: float):
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity, current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="asymmetric-fast-rsi-long", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="asymmetric-fast-rsi-long", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "actual_notional": minimums.actual_notional, "quantity": quantity.as_double()})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset(int(self.config.rsi_up_period), int(self.config.rsi_down_period))
        self._body_ema.reset()
        self._oversold.clear()
        self._stance_open = False
        self._clear_risk_state()
