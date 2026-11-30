from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema12-26-macd-rsi-synergy-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class Ema1226MacdRsiSynergyLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 12
    ema_slow: PositiveInt = 26
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.44


class Ema1226MacdRsiSynergyLong(Strategy):
    """EMA 12/26 and MACD crossover synergy with RSI filter, long-only close exit.

    FMZ index 3985 (Multi-Indicator-Trend-Momentum-Crossover-Strategy-EMA-Dual-Moving-
    Average-with-MACD-RSI-Synergy-System.md). Long on EMA12 cross above EMA26, MACD
    cross above signal, RSI below 70. Close when EMA crossunder, MACD crossunder, and
    RSI above 30. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; entries require a flat account with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    1-hour bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: Ema1226MacdRsiSynergyLongConfig) -> None:
        super().__init__(config)
        if config.ema_fast >= config.ema_slow:
            raise ValueError("ema_fast must be less than ema_slow")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_ema_fast: float | None = None
        self._prev_ema_slow: float | None = None
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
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
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        # A short net position is never held by this long-only strategy.
        stop_hit = in_position and (not is_long or self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ))
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if signals is None or self._has_pending():
            return
        buy_sig, sell_sig = signals
        if sell_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if buy_sig and not in_position:
            self._enter(bar.close.as_double())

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        prev_fast = self._prev_ema_fast
        prev_slow = self._prev_ema_slow
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._rsi.update_raw(close)
        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._rsi.initialized
        ):
            if self._ema_fast.initialized:
                self._prev_ema_fast = float(self._ema_fast.value)
            if self._ema_slow.initialized:
                self._prev_ema_slow = float(self._ema_slow.value)
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)
        if prev_fast is None or prev_slow is None or prev_macd is None or prev_signal is None:
            self._prev_ema_fast = float(self._ema_fast.value)
            self._prev_ema_slow = float(self._ema_slow.value)
            self._prev_macd = macd_line
            self._prev_signal = signal_line
            return None
        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)
        rsi_val = float(self._rsi.value) * 100.0
        buy_sig = (
            _crossed_over(prev_fast, prev_slow, ema_fast, ema_slow)
            and _crossed_over(prev_macd, prev_signal, macd_line, signal_line)
            and rsi_val < float(self.config.rsi_overbought)
        )
        sell_sig = (
            _crossed_under(prev_fast, prev_slow, ema_fast, ema_slow)
            and _crossed_under(prev_macd, prev_signal, macd_line, signal_line)
            and rsi_val > float(self.config.rsi_oversold)
        )
        self._prev_ema_fast = ema_fast
        self._prev_ema_slow = ema_slow
        self._prev_macd = macd_line
        self._prev_signal = signal_line
        if not trade:
            return buy_sig, sell_sig
        return buy_sig, sell_sig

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._rsi.reset()
        self._prev_ema_fast = None
        self._prev_ema_slow = None
        self._prev_macd = None
        self._prev_signal = None
        self._exit_pending = False
