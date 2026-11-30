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


STRATEGY_SLUG = "fib-golden-retrace-tsl-long"


class FibGoldenRetraceTslLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    price_lookback: PositiveInt = 50
    swing_length: PositiveInt = 1
    fib23: PositiveFloat = 0.236
    fib38: PositiveFloat = 0.382
    fib50: PositiveFloat = 0.5
    fib61: PositiveFloat = 0.618
    fib78: PositiveFloat = 0.786
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class FibGoldenRetraceTslLong(Strategy):
    """Fibonacci retracement levels with swing trailing stop long-only system.

    FMZ index 4694 (Fibonacci-Golden-Ratio-Retracement-Buying-Strategy.md).
    Rolling high/low over ``price_lookback`` feed Fibonacci retracement levels;
    swing high/low ``valuewhen`` TSL gates entries. Long when ``close > tsl`` and
    close is above any of the 23.6–78.6% levels; ``strategy.close`` when
    ``close < tsl`` and close is below any level. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: the single long entry goes only through the
    shared capital-fraction decision with the Runtime exposure snapshot. The
    swing TSL is re-anchored on every bar, so an added ``stop_loss_pct`` loss
    exit (not in the source) closes reduce-only when a completed bar low
    breaches the percentage below the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct
    loss exit and exit latch.
    """

    def __init__(self, config: FibGoldenRetraceTslLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        plb = int(config.price_lookback)
        sw = int(config.swing_length)
        self._highs: deque[float] = deque(maxlen=plb)
        self._lows: deque[float] = deque(maxlen=plb)
        self._swing_highs: deque[float] = deque(maxlen=sw)
        self._swing_lows: deque[float] = deque(maxlen=sw)
        self._prev_res: float | None = None
        self._prev_sup: float | None = None
        self._avn: int = 0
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
        # As in the original port, indicators do not advance while an order is working.
        pending = self._has_pending()
        signals = None if pending else self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if pending or signals is None:
            return
        buy_sig, sell_sig = signals
        if buy_sig and not in_position:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif sell_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit from the actual average fill; rebuilt from the cache after a restart."""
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

    def _fib_levels(self) -> tuple[float, float, float, float, float] | None:
        if len(self._highs) < self._highs.maxlen:
            return None
        price_high = max(self._highs)
        price_low = min(self._lows)
        price_range = price_high - price_low
        return (
            price_high - float(self.config.fib23) * price_range,
            price_high - float(self.config.fib38) * price_range,
            price_high - float(self.config.fib50) * price_range,
            price_high - float(self.config.fib61) * price_range,
            price_high - float(self.config.fib78) * price_range,
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._swing_highs.append(high)
        self._swing_lows.append(low)
        if (
            len(self._highs) < self._highs.maxlen
            or len(self._swing_highs) < self._swing_highs.maxlen
            or self._prev_res is None
            or self._prev_sup is None
        ):
            if len(self._swing_highs) == self._swing_highs.maxlen:
                self._prev_res = max(self._swing_highs)
                self._prev_sup = min(self._swing_lows)
            return None
        res = max(self._swing_highs)
        sup = min(self._swing_lows)
        avd = 1 if close > self._prev_res else -1 if close < self._prev_sup else 0
        if avd != 0:
            self._avn = avd
        tsl = sup if self._avn == 1 else res
        fibs = self._fib_levels()
        buy_sig = sell_sig = False
        if trade and fibs is not None:
            f23, f38, f50, f61, f78 = fibs
            above_fib = (
                close > f23
                or close > f38
                or close > f50
                or close > f61
                or close > f78
            )
            below_fib = (
                close < f23
                or close < f38
                or close < f50
                or close < f61
                or close < f78
            )
            buy_sig = close > tsl and above_fib
            sell_sig = close < tsl and below_fib
        self._prev_res = res
        self._prev_sup = sup
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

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
        self._highs.clear()
        self._lows.clear()
        self._swing_highs.clear()
        self._swing_lows.clear()
        self._prev_res = None
        self._prev_sup = None
        self._avn = 0
        self._exit_pending = False
