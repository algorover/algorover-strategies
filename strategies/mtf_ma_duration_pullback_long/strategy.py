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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mtf-ma-duration-pullback-long"
MIN_STOP_LOSS_PCT = 0.1


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _duration_long_signal(
    closes: list[float],
    ema20w: float,
    sma100: float,
    sma50: float,
    ema20: float,
    days_above: int,
    dip_pct: float,
) -> bool:
    """Pine ``longCondition`` with clean / pullback branches."""
    if len(closes) < days_above + 1:
        return False
    current = closes[-1]
    long_condition = True
    clean = True
    for i in range(days_above + 1):
        c = closes[-1 - i]
        if c < ema20w or c < sma100 or current > sma50:
            long_condition = False
            clean = False
            break
    if not clean:
        long_condition = True
        for i in range(days_above + 1):
            c = closes[-1 - i]
            dip = -100.0 * (current - ema20) / ema20 if ema20 != 0.0 else 0.0
            if c > ema20w or c > sma100 or current >= ema20 or dip < dip_pct:
                long_condition = False
                break
    return long_condition


class MtfMaDurationPullbackLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    weekly_ema_length: PositiveInt = 20
    sma100_length: PositiveInt = 100
    sma50_length: PositiveInt = 50
    ema20_length: PositiveInt = 20
    days_above: PositiveInt = 14
    dip_pct: PositiveFloat = 5.9
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 150
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfMaDurationPullbackLong(Strategy):
    """Weekly EMA plus SMA duration filter with pullback dip entry (long only).

    FMZ index 3854 (Multi-Moving-Average-Trend-Following-Strategy-Long-term-Investment-Signal-System-Based-on-EMA-and-SMA-Indicators.md).
    Executable Pine: weekly ``request.security`` EMA(20); chart SMA(100/50) and EMA(20);
  ``longCondition`` from dual ``for`` loops over ``daysAbove`` bars; ``strategy.entry`` long
    when true (no explicit close). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; weekly
    ``request.security`` → native ``1-WEEK-LAST-EXTERNAL``.

    Managed runtime contract: every long opening is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (long only, no
    adds). The source defines no exit at all; a percent stop from the actual average
    entry (``stop_loss_pct``) is checked on completed bars and latches: cancel open
    orders and keep closing reduce-only until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, percent stop and exit
    latch.
    """

    def __init__(self, config: MtfMaDurationPullbackLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self.weekly_bar_type = _derive_bar_type(config.instrument_id, config.weekly_bar_spec)
        self._weekly_ema = ExponentialMovingAverage(int(config.weekly_ema_length))
        self._sma100 = SimpleMovingAverage(int(config.sma100_length))
        self._sma50 = SimpleMovingAverage(int(config.sma50_length))
        self._ema20 = ExponentialMovingAverage(int(config.ema20_length))
        self._ema20w = 0.0
        self._closes: deque[float] = deque(maxlen=int(config.days_above) + 2)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.weekly_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.weekly_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance_signal(data, trade=False)
            elif data.bar_type == self.weekly_bar_type:
                self._advance_weekly(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.weekly_bar_type:
            self._advance_weekly(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig = self._advance_signal(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if long_sig is None or self._has_pending() or not long_sig:
            return
        if not is_long and not is_short:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance_weekly(self, bar: Bar) -> None:
        self._weekly_ema.update_raw(bar.close.as_double())
        if self._weekly_ema.initialized:
            self._ema20w = float(self._weekly_ema.value)

    def _advance_signal(self, bar: Bar, *, trade: bool) -> bool | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._sma100.update_raw(close)
        self._sma50.update_raw(close)
        self._ema20.update_raw(close)
        if (
            not self._sma100.initialized
            or not self._sma50.initialized
            or not self._ema20.initialized
            or not self._weekly_ema.initialized
            or self._ema20w <= 0.0
        ):
            return None
        if not trade:
            return None
        sma100 = float(self._sma100.value)
        sma50 = float(self._sma50.value)
        ema20 = float(self._ema20.value)
        return _duration_long_signal(
            list(self._closes),
            self._ema20w,
            sma100,
            sma50,
            ema20,
            int(self.config.days_above),
            float(self.config.dip_pct),
        )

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

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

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
        self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._weekly_ema.reset()
        self._sma100.reset()
        self._sma50.reset()
        self._ema20.reset()
        self._ema20w = 0.0
        self._closes.clear()
