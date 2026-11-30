from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ma-ribbon-macd-dual-cross-long"


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def signal_line(self) -> float:
        return float(self.signal.value)

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = float(self.fast.value) - float(self.slow.value)
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MaRibbonMacdDualCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_fast_length: PositiveInt = 9
    ma_slow_length: PositiveInt = 21
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaRibbonMacdDualCrossLong(Strategy):
    """EMA ribbon and MACD dual crossover long with signal close.

    FMZ index 3774 (Multi-Period-Moving-Average-Ribbon-and-MACD-Crossover-Strategy-System.md).
    Long on simultaneous ``crossover(ema9, ema21)`` and ``crossover(macd, signal)``; close on
    either MA or MACD crossunder. Pine daily ``newDay`` signal reset omitted (24/7 crypto).
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: the long entry goes only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The source has no stop; the added
    ``stop_loss_pct`` closes when a completed bar low breaches that distance below the
    actual average entry (so it also covers a restart); a net long without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MaRibbonMacdDualCrossLongConfig) -> None:
        super().__init__(config)
        if config.ma_fast_length >= config.ma_slow_length:
            raise ValueError("ma_fast_length must be less than ma_slow_length")
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma_fast = ExponentialMovingAverage(int(config.ma_fast_length))
        self._ma_slow = ExponentialMovingAverage(int(config.ma_slow_length))
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._prev_ma_fast: float | None = None
        self._prev_ma_slow: float | None = None
        self._prev_macd_line: float | None = None
        self._prev_signal_line: float | None = None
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar.close.as_double(), trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return

        buy, sell = signals
        close = bar.close.as_double()
        if buy and not is_long:
            self._enter(OrderSide.BUY, close)
        elif sell and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool] | None:
        prev_ma_fast = self._prev_ma_fast
        prev_ma_slow = self._prev_ma_slow
        prev_macd = self._prev_macd_line
        prev_signal = self._prev_signal_line

        self._ma_fast.update_raw(close)
        self._ma_slow.update_raw(close)
        self._macd.update_raw(close)

        if not self._ma_fast.initialized or not self._ma_slow.initialized or not self._macd.initialized:
            if self._ma_fast.initialized and self._ma_slow.initialized:
                self._prev_ma_fast = float(self._ma_fast.value)
                self._prev_ma_slow = float(self._ma_slow.value)
            if self._macd.initialized:
                self._prev_macd_line = self._macd.line
                self._prev_signal_line = self._macd.signal_line
            return None

        ma_fast = float(self._ma_fast.value)
        ma_slow = float(self._ma_slow.value)
        macd_line = self._macd.line
        signal_line = self._macd.signal_line

        buy = sell = False
        if trade and prev_ma_fast is not None and prev_ma_slow is not None:
            ma_cross_up = crossed_over(prev_ma_fast, prev_ma_slow, ma_fast, ma_slow)
            ma_cross_dn = crossed_under(prev_ma_fast, prev_ma_slow, ma_fast, ma_slow)
            if prev_macd is not None and prev_signal is not None:
                macd_cross_up = crossed_over(prev_macd, prev_signal, macd_line, signal_line)
                macd_cross_dn = crossed_under(prev_macd, prev_signal, macd_line, signal_line)
                buy = ma_cross_up and macd_cross_up
                sell = ma_cross_dn or macd_cross_dn
            else:
                sell = ma_cross_dn

        self._prev_ma_fast = ma_fast
        self._prev_ma_slow = ma_slow
        self._prev_macd_line = macd_line
        self._prev_signal_line = signal_line
        if not trade:
            return None
        return buy, sell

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
        self._ma_fast.reset()
        self._ma_slow.reset()
        self._macd.reset()
        self._prev_ma_fast = None
        self._prev_ma_slow = None
        self._prev_macd_line = None
        self._prev_signal_line = None
        self._exit_pending = False
