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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "minervini-ma252-breakout-long"


class MinerviniMa252BreakoutLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_length: PositiveInt = 260
    ma50_length: PositiveInt = 50
    ma150_length: PositiveInt = 150
    ma200_length: PositiveInt = 200
    ma200_trend_bars: PositiveInt = 22
    min_above_low_pct: PositiveFloat = 25.0
    max_below_high_pct: PositiveFloat = 25.0
    take_profit_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 5.0
    min_price: PositiveFloat = 0.3
    warmup_days: PositiveInt = 300
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MinerviniMa252BreakoutLong(Strategy):
    """Mark Minervini-style multi-MA breakout long with percent exits.

    FMZ index 3561 (Trend-Following-Strategy-Based-on-Moving-Average.md). Long when
    price and MA stack align with 52-week range filters; close at +10% or -5% from
    entry average. Pine ``close>0.3`` stock filter kept for parity. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the 0.30
    account-balance notional fraction). The source close-based take-profit and stop from
    the actual average entry are evaluated on every completed bar (also after a restart,
    before indicators are warm); a net position without a strategy position record is
    closed. Exits latch (cancel orders, reduce-only close) until flat with nothing pending.
    """

    def __init__(self, config: MinerviniMa252BreakoutLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma50 = SimpleMovingAverage(int(config.ma50_length))
        self._ma150 = SimpleMovingAverage(int(config.ma150_length))
        self._ma200 = SimpleMovingAverage(int(config.ma200_length))
        self._highs: deque[float] = deque(maxlen=int(config.lookback_length))
        self._lows: deque[float] = deque(maxlen=int(config.lookback_length))
        self._ma200_history: deque[float] = deque(maxlen=int(config.ma200_trend_bars) + 1)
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

        buy_sig = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        exit_hit = is_long and self._risk_exit_hit(bar.close.as_double())
        if self._exit_pending or exit_hit:
            if self._latch_exit(is_long):
                return
            is_long = False

        if self._has_pending():
            return

        if buy_sig and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._ma50.update_raw(close)
        self._ma150.update_raw(close)
        self._ma200.update_raw(close)
        if not (
            self._ma50.initialized
            and self._ma150.initialized
            and self._ma200.initialized
            and len(self._highs) == self._highs.maxlen
            and len(self._lows) == self._lows.maxlen
        ):
            return False

        ma50 = float(self._ma50.value)
        ma150 = float(self._ma150.value)
        ma200 = float(self._ma200.value)
        self._ma200_history.append(ma200)
        if len(self._ma200_history) < self._ma200_history.maxlen:
            return False

        ma200_old = self._ma200_history[0]
        lowest = min(self._lows)
        highest = max(self._highs)
        above_lo = ((close / lowest) - 1.0) * 100.0 if lowest > 0 else 0.0
        below_hi = (1.0 - (close / highest)) * 100.0 if highest > 0 else 100.0

        trigger = (
            close > ma150
            and close > ma200
            and ma150 > ma200
            and ma200 > ma200_old
            and ma50 > ma150
            and ma50 > ma200
            and close > ma50
            and above_lo >= float(self.config.min_above_low_pct)
            and below_hi <= float(self.config.max_below_high_pct)
            and close > float(self.config.min_price)
        )
        return trade and trigger

    def _risk_exit_hit(self, close: float) -> bool:
        """Source exits: close above take-profit or below stop from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        avg = float(positions[0].avg_px_open)
        if avg <= 0.0:
            return True
        tp_hit = close * 100.0 > avg * (100.0 + float(self.config.take_profit_pct))
        sl_hit = close * 100.0 < avg * (100.0 - float(self.config.stop_loss_pct))
        return tp_hit or sl_hit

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
        self._ma50.reset()
        self._ma150.reset()
        self._ma200.reset()
        self._highs.clear()
        self._lows.clear()
        self._ma200_history.clear()
        self._exit_pending = False
