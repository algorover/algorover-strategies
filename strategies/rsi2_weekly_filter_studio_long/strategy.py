from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi2-weekly-filter-studio-long"


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._prev_close: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        if self._prev_close is None:
            self._prev_close = close
            return
        delta = close - self._prev_close
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if self._avg_gain is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) == self.period:
                self._avg_gain = sum(self._seed_gains) / self.period
                self._avg_loss = sum(self._seed_losses) / self.period
                if self._avg_loss == 0.0:
                    self.value = 100.0
                else:
                    rs = self._avg_gain / self._avg_loss
                    self.value = 100.0 - 100.0 / (1.0 + rs)
        else:
            assert self._avg_loss is not None
            self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
            self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
            if self._avg_loss == 0.0:
                self.value = 100.0
            else:
                rs = self._avg_gain / self._avg_loss
                self.value = 100.0 - 100.0 / (1.0 + rs)
        self._prev_close = close


class _PineWma:
    def __init__(self, period: int) -> None:
        self.period = max(1, period)
        self._values: deque[float] = deque(maxlen=self.period)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        weights = range(1, self.period + 1)
        self.value = sum(v * w for v, w in zip(self._values, weights, strict=True)) / sum(weights)
        return self.value


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self.length:
                return
            self.value = sum(self._pending) / self.length
            return
        self.value = ((self.length - 1) * self.value + tr) / self.length


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class Rsi2WeeklyFilterStudioLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    base_rsi_length: PositiveInt = 2
    rsi_entry_threshold: PositiveFloat = 10.0
    rsi_exit_threshold: PositiveFloat = 70.0
    enable_weekly_rsi_filter: bool = True
    weekly_rsi_length: PositiveInt = 2
    weekly_oversold: PositiveFloat = 30.0
    enable_wma_filter: bool = False
    wma_length: PositiveInt = 100
    enable_second_rsi_filter: bool = False
    second_rsi_length: PositiveInt = 14
    second_rsi_oversold: PositiveFloat = 20.0
    enable_atr_filter: bool = True
    atr_avg_length: PositiveInt = 14
    atr_filter_factor: PositiveFloat = 2.0
    exit_rsi_length: PositiveInt = 4
    exit_rsi_wma_length: PositiveInt = 2
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Rsi2WeeklyFilterStudioLong(Strategy):
    """RSI(2) WMA crossunder entry with weekly/daily filters; daily RSI exit.

    FMZ index 5713 (Advanced-RSI-Indicator-Trading-Strategy.md). Long on
    ``crossunder(wma(rsi(2),2), 10)`` with optional weekly RSI, WMA, second RSI,
    and ATR drop filters (defaults match Pine). Exit when daily ``wma(rsi(4),2) > 70``.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; ``request.security`` weekly
    and daily paths use native ``1-WEEK`` / ``1-DAY`` bars.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). The source has no loss exit, so ``stop_loss_pct`` closes the
    long when a completed 1-hour signal bar low breaches that distance below the actual
    average entry (also after a restart); a net position without a strategy position record
    is closed. Risk exits latch (cancel orders, reduce-only close) until flat with nothing
    pending; no entry on that path.
    """

    def __init__(self, config: Rsi2WeeklyFilterStudioLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = BarType.from_str(f"{config.instrument_id}-{config.daily_bar_spec}")
        self.weekly_bar_type = BarType.from_str(f"{config.instrument_id}-{config.weekly_bar_spec}")
        self._base_rsi = _WilderRsi(int(config.base_rsi_length))
        self._vrsi_wma = _PineWma(2)
        self._prev_vrsi: float | None = None
        self._weekly_rsi = _WilderRsi(int(config.weekly_rsi_length))
        self._daily_exit_rsi = _WilderRsi(int(config.exit_rsi_length))
        self._exit_rsi_wma = _PineWma(int(config.exit_rsi_wma_length))
        self._second_rsi = _WilderRsi(int(config.second_rsi_length))
        self._second_rsi_wma = _PineWma(2)
        self._chart_wma = _PineWma(int(config.wma_length))
        self._atr1 = _WilderAtr(1)
        self._atr_avg = _WilderAtr(int(config.atr_avg_length))
        self._exit_rsi_value = 50.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.request_bars(self.weekly_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)
        self.subscribe_bars(self.weekly_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.weekly_bar_type:
            self._update_weekly(data.close.as_double())
        elif data.bar_type == self.daily_bar_type:
            self._update_daily_exit(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.weekly_bar_type:
            self._update_weekly(bar.close.as_double())
            return
        if bar.bar_type == self.daily_bar_type:
            self._update_daily_exit(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        enter_long, close_long = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return
        trade_id = self.config.instrument_id
        if close_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if enter_long and not is_long:
            self._enter(bar.close.as_double())

    def _update_weekly(self, close: float) -> None:
        self._weekly_rsi.update(close)

    def _update_daily_exit(self, close: float) -> None:
        self._daily_exit_rsi.update(close)
        if self._daily_exit_rsi.initialized and self._daily_exit_rsi.value is not None:
            wma = self._exit_rsi_wma.update(float(self._daily_exit_rsi.value))
            if wma is not None:
                self._exit_rsi_value = wma

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._base_rsi.update(close)
        vrsi = None
        if self._base_rsi.initialized and self._base_rsi.value is not None:
            vrsi = self._vrsi_wma.update(float(self._base_rsi.value))
        self._second_rsi.update(close)
        self._chart_wma.update(close)
        self._atr1.update(high, low, close)
        self._atr_avg.update(high, low, close)

        enter_long = close_long = False
        if not trade or vrsi is None or self._prev_vrsi is None:
            if vrsi is not None:
                self._prev_vrsi = vrsi
            return enter_long, close_long

        cross_entry = crossed_under(
            self._prev_vrsi,
            float(self.config.rsi_entry_threshold),
            vrsi,
            float(self.config.rsi_entry_threshold),
        )
        weekly_ok = (
            not self.config.enable_weekly_rsi_filter
            or (
                self._weekly_rsi.initialized
                and float(self._weekly_rsi.value or 100.0) < float(self.config.weekly_oversold)
            )
        )
        second_ok = True
        if self.config.enable_second_rsi_filter and self._second_rsi.initialized:
            sec_wma = self._second_rsi_wma.update(float(self._second_rsi.value or 50.0))
            second_ok = sec_wma is not None and sec_wma < float(self.config.second_rsi_oversold)
        wma_ok = True
        if self.config.enable_wma_filter:
            wma_ok = self._chart_wma.initialized and close > float(self._chart_wma.value or 0.0)
        atr_ok = True
        if self.config.enable_atr_filter and self._atr1.initialized and self._atr_avg.initialized:
            drop = float(self._atr1.value or 0.0) >= float(self._atr_avg.value or 0.0) * float(
                self.config.atr_filter_factor
            )
            atr_ok = not drop

        enter_long = cross_entry and weekly_ok and second_ok and wma_ok and atr_ok
        close_long = self._exit_rsi_value > float(self.config.rsi_exit_threshold)
        self._prev_vrsi = vrsi
        return enter_long, close_long

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.daily_bar_type)
        self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._prev_vrsi = None
        self._exit_rsi_value = 50.0
