from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _pine_rising(values: deque[float], length: int) -> bool:
    if len(values) < length + 1:
        return False
    series = list(values)[-(length + 1) :]
    for i in range(length):
        if series[i + 1] <= series[i]:
            return False
    return True


def _pine_falling(values: deque[float], length: int) -> bool:
    if len(values) < length + 1:
        return False
    series = list(values)[-(length + 1) :]
    for i in range(length):
        if series[i + 1] >= series[i]:
            return False
    return True


STRATEGY_SLUG = "roc-pct-smooth-reversal-long"


class RocPctSmoothReversalLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    roc_length: PositiveInt = 9
    max_history: PositiveInt = 200
    smooth_length: PositiveInt = 10
    buy_threshold: float = -80.0
    sell_threshold: float = 80.0
    rising_bars: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RocPctSmoothReversalLong(Strategy):
    """Normalized ROC percentage with SMA smoothing and reversal entries.

    FMZ index 3102 (Rate-of-Change-Optimization-Strategy.md). ``rocPercentage``
    is current ROC over rolling max ROC; SMA-smoothed series triggers long when
    ``rising(3)`` and below ``-80``, closes when ``falling(3)`` and above ``80``.
    Long only. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate, added
    percent stop from the actual average entry with an exit latch, reduce-only exits.
    Changelog 2026-08-13: use rolling ``ta.highest(roc, maxHistory)`` from first
    ROC bar (not after a full 200-bar window).
    """

    def __init__(self, config: RocPctSmoothReversalLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.roc_length) + int(config.max_history) + 5)
        self._roc_history: deque[float] = deque(maxlen=int(config.max_history))
        self._smooth_sma = SimpleMovingAverage(config.smooth_length)
        self._smooth_history: deque[float] = deque(maxlen=int(config.rising_bars) + 5)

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
        buy_signal, sell_signal = self._advance(bar, trade=True)
        if self._risk_exit(bar):
            return
        if buy_signal is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and sell_signal:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if buy_signal and not is_long:
            self._enter(close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool | None, bool]:
        close = bar.close.as_double()
        buy_signal = sell_signal = False
        ready = False

        length = int(self.config.roc_length)
        if len(self._closes) >= length:
            prior = self._closes[-length]
            roc = 0.0 if prior == 0.0 else 100.0 * (close - prior) / prior
            self._roc_history.append(roc)
            if self._roc_history:
                max_roc = max(self._roc_history)
                if max_roc != 0.0:
                    roc_pct = (roc / max_roc) * 100.0
                    self._smooth_sma.update_raw(roc_pct)
                    if self._smooth_sma.initialized:
                        smooth = float(self._smooth_sma.value)
                        self._smooth_history.append(smooth)
                        ready = True
                        if trade:
                            rise_len = int(self.config.rising_bars)
                            buy_signal = _pine_rising(
                                self._smooth_history, rise_len
                            ) and smooth < float(self.config.buy_threshold)
                            sell_signal = _pine_falling(
                                self._smooth_history, rise_len
                            ) and smooth > float(self.config.sell_threshold)

        self._closes.append(close)
        if not ready:
            return None, False
        return buy_signal, sell_signal

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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
        """Percent stop from the actual average entry, checked on a completed bar."""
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._closes.clear()
        self._roc_history.clear()
        self._smooth_sma.reset()
        self._smooth_history.clear()
