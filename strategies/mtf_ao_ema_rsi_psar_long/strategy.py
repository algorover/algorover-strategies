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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-ao-ema-rsi-psar-long"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _CloseSmaDiff:
    """SMA(short) - SMA(long) of close, matching Pine AO on this source."""

    def __init__(self, short_period: int, long_period: int) -> None:
        self._short = deque(maxlen=short_period)
        self._long = deque(maxlen=long_period)
        self.value: float | None = None
        self._prev: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        self._prev = self.value
        self._short.append(close)
        self._long.append(close)
        if len(self._long) == self._long.maxlen:
            short_sma = sum(self._short) / len(self._short)
            long_sma = sum(self._long) / len(self._long)
            self.value = short_sma - long_sma

    def crossed_over_zero(self) -> bool:
        if self._prev is None or self.value is None:
            return False
        return self._prev <= 0.0 and self.value > 0.0

    def reset(self) -> None:
        self._short.clear()
        self._long.clear()
        self.value = None
        self._prev = None


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.value: float | None = None
        self._up = True
        self._ep: float | None = None
        self._af = start
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        if self.value is None:
            self._up = close >= self._prev_close
            self.value = min(self._prev_low, low) if self._up else max(self._prev_high, high)
            self._ep = max(self._prev_high, high) if self._up else min(self._prev_low, low)
        else:
            assert self._ep is not None
            candidate = self.value + self._af * (self._ep - self.value)
            if self._up:
                candidate = min(candidate, self._prev_low, low)
                if low < candidate:
                    self._up = False
                    candidate = self._ep
                    self._ep = low
                    self._af = self.start
                elif high > self._ep:
                    self._ep = high
                    self._af = min(self.maximum, self._af + self.increment)
            else:
                candidate = max(candidate, self._prev_high, high)
                if high > candidate:
                    self._up = True
                    candidate = self._ep
                    self._ep = high
                    self._af = self.start
                elif low < self._ep:
                    self._ep = low
                    self._af = min(self.maximum, self._af + self.increment)
            self.value = candidate
        self._prev_high, self._prev_low, self._prev_close = high, low, close

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self.value = None
        self._up = True
        self._ep = None
        self._af = self.start
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None


class MtfAoEmaRsiPsarLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ao_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    rsi_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    ema_psar_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    ao_period: PositiveInt = 34
    ema_period: PositiveInt = 100
    rsi_period: PositiveInt = 14
    psar_start: PositiveFloat = 0.02
    psar_increment: PositiveFloat = 0.02
    psar_max: PositiveFloat = 0.2
    reward_risk_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfAoEmaRsiPsarLong(Strategy):
    """Multi-timeframe AO cross long with EMA/RSI filters and PSAR bracket exits.

    FMZ index 4045 (Multi-Timeframe-EMA-RSI-AO-PSAR-Dynamic-Stop-Loss-and-Take-Profit-Strategy.md).
    Executable Pine ``period: 1d``: buy when prior AO crosses above zero with AO>0, close above
    1h EMA100, and 15m RSI>=50; PSAR stop with 2:1 take-profit. Long-only (sellCond only updates exit).
    Source TF 1d → ``1-DAY`` chart; AO 5m, RSI 15m, EMA/PSAR 1h feeds.
    2026-08-18: buy uses ``crossover(ao[1],0)``; PSAR stop ratchets while long.

    Strategy Refactor V3: the entry goes only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The PSAR stop and 2:1 take profit are kept
    (the source re-arms a missing bracket from PSAR, e.g. after a restart); bracket exits
    latch until flat with nothing pending. A position that still has no stop, a net
    short, or a position without a strategy position record is closed through the latch.
    The Nautilus RSI value is on a 0-1 scale while the threshold is 50; the port keeps
    that comparison.
    """

    def __init__(self, config: MtfAoEmaRsiPsarLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.ao_bar_type = _derive_bar_type(config.instrument_id, config.ao_bar_spec)
        self.rsi_bar_type = _derive_bar_type(config.instrument_id, config.rsi_bar_spec)
        self.ema_psar_bar_type = _derive_bar_type(config.instrument_id, config.ema_psar_bar_spec)
        ao_long = int(config.ao_period) * 2
        self._ao = _CloseSmaDiff(int(config.ao_period), ao_long)
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._psar = _ParabolicSar(
            float(config.psar_start),
            float(config.psar_increment),
            float(config.psar_max),
        )
        self._ao_val = 0.0
        self._ao_ready = False
        self._ema_val = 0.0
        self._ema_ready = False
        self._rsi_val = 0.0
        self._rsi_ready = False
        self._psar_val = 0.0
        self._psar_ready = False
        self._stop_price = 0.0
        self._take_profit = 0.0
        self._signal_prev_ao: float | None = None
        self._signal_prev_prev_ao: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (
            self.signal_bar_type,
            self.ao_bar_type,
            self.rsi_bar_type,
            self.ema_psar_bar_type,
        ):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.signal_bar_type:
            self._evaluate_signal(data, trade=False)
        elif data.bar_type == self.ao_bar_type:
            self._advance_ao(data.close.as_double())
        elif data.bar_type == self.rsi_bar_type:
            self._advance_rsi(data.close.as_double())
        elif data.bar_type == self.ema_psar_bar_type:
            self._advance_ema_psar(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.ao_bar_type:
            self._advance_ao(bar.close.as_double())
            return
        if bar.bar_type == self.rsi_bar_type:
            self._advance_rsi(bar.close.as_double())
            return
        if bar.bar_type == self.ema_psar_bar_type:
            self._advance_ema_psar(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)

        if is_long and self._psar_ready:
            if self._stop_price > 0.0:
                self._stop_price = max(self._stop_price, self._psar_val)
            else:
                self._arm_bracket(close)

        exit_hit = in_position and self._exit_hit(close, low, is_long=is_long)
        if exit_hit:
            self._clear_bracket()
            is_long = False

        buy = self._evaluate_signal(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if buy and not is_long and not self._has_pending():
            self._arm_bracket(close)
            self._enter(close)

    def _exit_hit(self, close: float, low: float, *, is_long: bool) -> bool:
        if not self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if not is_long or self._stop_price <= 0.0:
            # Long-only: a net short, or a long still without a stop, is closed.
            return True
        return low <= self._stop_price or close >= self._take_profit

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

    def _advance_ao(self, close: float) -> None:
        self._ao.update(close)
        if self._ao.initialized:
            self._ao_val = float(self._ao.value)
            self._ao_ready = True

    def _advance_rsi(self, close: float) -> None:
        self._rsi.update_raw(close)
        if self._rsi.initialized:
            self._rsi_val = float(self._rsi.value)
            self._rsi_ready = True

    def _advance_ema_psar(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._ema.update_raw(close)
        self._psar.update(bar.high.as_double(), bar.low.as_double(), close)
        if self._ema.initialized:
            self._ema_val = float(self._ema.value)
            self._ema_ready = True
        if self._psar.initialized and self._psar.value is not None:
            self._psar_val = float(self._psar.value)
            self._psar_ready = True

    def _evaluate_signal(self, bar: Bar, *, trade: bool) -> bool:
        if not all((self._ao_ready, self._ema_ready, self._rsi_ready, self._psar_ready)):
            return False
        close = bar.close.as_double()
        ao_cross = (
            self._signal_prev_ao is not None
            and self._signal_prev_prev_ao is not None
            and self._signal_prev_prev_ao <= 0.0
            and self._signal_prev_ao > 0.0
        )
        buy = (
            ao_cross
            and self._ao_val > 0.0
            and close > self._ema_val
            and self._rsi_val >= 50.0
        )
        if bar.bar_type == self.signal_bar_type:
            self._signal_prev_prev_ao = self._signal_prev_ao
            self._signal_prev_ao = self._ao_val
        if not trade:
            return False
        return buy

    def _arm_bracket(self, close: float) -> None:
        stop = self._psar_val
        risk = close - stop
        if risk <= 0.0:
            risk = close * 0.01
            stop = close - risk
        self._stop_price = stop
        self._take_profit = close + float(self.config.reward_risk_ratio) * risk

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in (
            self.signal_bar_type,
            self.ao_bar_type,
            self.rsi_bar_type,
            self.ema_psar_bar_type,
        ):
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._ao.reset()
        self._ema.reset()
        self._rsi.reset()
        self._psar.reset()
        self._ao_ready = False
        self._ema_ready = False
        self._rsi_ready = False
        self._psar_ready = False
        self._signal_prev_ao = None
        self._signal_prev_prev_ao = None
        self._clear_bracket()
        self._exit_pending = False
