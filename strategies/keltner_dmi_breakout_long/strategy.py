from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "keltner-dmi-breakout-long"


class _PineRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._pending: list[float] = []

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._pending.clear()


class _PineDmi:
    def __init__(self, dilen: int) -> None:
        self._tr_rma = _PineRma(dilen)
        self._plus_rma = _PineRma(dilen)
        self._minus_rma = _PineRma(dilen)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        truerange = self._tr_rma.update(tr)
        plus = self._plus_rma.update(plus_dm)
        minus = self._minus_rma.update(minus_dm)
        if truerange is None or plus is None or minus is None or truerange == 0.0:
            return
        self.plus_di = 100.0 * plus / truerange
        self.minus_di = 100.0 * minus / truerange
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._tr_rma.reset()
        self._plus_rma.reset()
        self._minus_rma.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self._initialized = False


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class KeltnerDmiBreakoutLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ribbon_period: PositiveInt = 46
    keltner_length: PositiveInt = 81
    keltner_multiplier: PositiveFloat = 2.5
    use_true_range: bool = True
    di_length: PositiveInt = 19
    dmi_benchmark: PositiveFloat = 27.0
    take_profit_1_pct: PositiveFloat = 4.5
    take_profit_1_fraction: PositiveFloat = 0.15
    take_profit_2_pct: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 4.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class KeltnerDmiBreakoutLong(Strategy):
    """Daily Keltner upper breakout with EMA/SMA ribbon and +DI filter.

    FMZ index 3631 (Keltner-Channel-Trend-Based-Strategy.md). Long when EMA>SMA,
    open inside channel, close above upper, +DI>-DI and +DI>benchmark; partial
    TP at 4.5% then full TP at 20%; stop 4% or close below lower Keltner.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Dual ``strategy.exit`` qty
    clips approximated with one partial then full exit.

    Changelog 2026-08-17: initial port; backtest date filter omitted.
    Review 2026-08-17: wait on SMA ``initialized`` (Nautilus ``value`` is 0.0
    before the window fills, not None).

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. The percent stop and both targets
    are rebuilt every bar from the actual average entry price of the cached position
    (restart-safe). The stop, the lower-Keltner exit and the full target cancel open
    orders and close reduce-only through a persistent latch until actually flat with
    nothing pending, with no entry on that path. The partial target closes a fraction
    of the actual position reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill stop and
    exit latch (the stop was previously anchored to the signal close).
    """

    def __init__(self, config: KeltnerDmiBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        if not 0.0 < config.take_profit_1_fraction <= 1.0:
            raise ValueError("take_profit_1_fraction must be in (0, 1]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        klen = int(config.keltner_length)
        self._closes: deque[float] = deque(maxlen=klen + 2)
        self._ranges: deque[float] = deque(maxlen=klen + 2)
        self._keltner_mid = SimpleMovingAverage(klen)
        self._range_ma = SimpleMovingAverage(klen)
        self._ribbon_sma = SimpleMovingAverage(int(config.ribbon_period))
        self._dmi = _PineDmi(int(config.di_length))
        self._ema: float | None = None
        self._tp1_done = False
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar, trade=True)
        if state is None:
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        lower = state["lower"]
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        elif is_long:
            levels = self._exit_levels()
            if levels is None:
                # Net position without a strategy position record: exit rather than hold unprotected.
                self._latch_exit(True)
                return
            entry, tp1_price, tp2_price = levels
            stop_pct = float(self.config.stop_loss_pct)
            if close < lower or low * 100.0 <= entry * (100.0 - stop_pct):
                self._latch_exit(True)
                return
            if not self._tp1_done and high >= tp1_price:
                self._partial_close(float(self.config.take_profit_1_fraction))
                self._tp1_done = True
            if high >= tp2_price:
                self._latch_exit(True)
                return

        if self._has_pending():
            return

        if state["entry_long"] and not is_long:
            self._enter(close)
            self._tp1_done = False

    def _exit_levels(self) -> tuple[float, float, float] | None:
        """Targets from the actual average fill; restart-safe (read from cache)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        avg = float(positions[0].avg_px_open)
        if avg <= 0.0:
            return None
        return (
            avg,
            avg * (1.0 + float(self.config.take_profit_1_pct) / 100.0),
            avg * (1.0 + float(self.config.take_profit_2_pct) / 100.0),
        )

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
        self._tp1_done = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        close = bar.close.as_double()
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        tr = max(high - low, 0.0)
        if self.config.use_true_range and self._closes:
            prev_close = self._closes[-1]
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))

        self._closes.append(close)
        self._ranges.append(tr if self.config.use_true_range else high - low)
        self._keltner_mid.update_raw(close)
        self._range_ma.update_raw(self._ranges[-1])
        self._ribbon_sma.update_raw(close)
        self._dmi.update(high, low, close)
        self._ema = ema_next(self._ema, close, int(self.config.ribbon_period))

        if (
            not self._keltner_mid.initialized
            or not self._range_ma.initialized
            or not self._ribbon_sma.initialized
            or self._ema is None
            or not self._dmi.initialized
        ):
            return None

        mid = float(self._keltner_mid.value)
        rangema = float(self._range_ma.value)
        mult = float(self.config.keltner_multiplier)
        upper = mid + rangema * mult
        lower = mid - rangema * mult
        sma = float(self._ribbon_sma.value)
        ema = self._ema
        ut = sma < ema
        entry_long = (
            ut
            and open_px > lower
            and open_px < upper
            and close > upper
            and self._dmi.plus_di > self._dmi.minus_di
            and self._dmi.plus_di > float(self.config.dmi_benchmark)
        )
        if not trade:
            return None
        return {"lower": lower, "upper": upper, "entry_long": entry_long}

    def _partial_close(self, fraction: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or self.instrument is None:
            return
        pos = positions[0]
        raw = float(pos.quantity) * fraction
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if qty is None or qty.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ranges.clear()
        self._keltner_mid.reset()
        self._range_ma.reset()
        self._ribbon_sma.reset()
        self._dmi.reset()
        self._ema = None
        self._tp1_done = False
        self._exit_pending = False
