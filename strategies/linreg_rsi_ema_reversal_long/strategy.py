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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "linreg-rsi-ema-reversal-long"


def _linreg(values: list[float]) -> float:
    count = len(values)
    if count == 0:
        return 0.0
    if count == 1:
        return values[0]
    xs = list(range(count))
    x_mean = (count - 1) / 2.0
    y_mean = sum(values) / count
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, values, strict=True))
    den = sum((x - x_mean) ** 2 for x in xs)
    slope = 0.0 if den == 0 else num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (count - 1)


class LinregRsiEmaReversalLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    linreg_length: PositiveInt = 200
    rsi_length: PositiveInt = 21
    ema_length: PositiveInt = 50
    use_first_logic: bool = True
    use_second_logic: bool = False
    overbought: float = 50.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LinregRsiEmaReversalLong(Strategy):
    """Linear-regression RSI crossing its EMA — long-only mean-reversion entries.

    FMZ index 3582 (Quantitative-Trading-Strategy-Based-on-Linear-Regression-RSI.md).
    Executable Pine: ``linreg(close,200)`` → ``rsi(lr,21)`` → ``ema(rsi,50)``; default
    ``first_type`` long on ``crossover(rsi, ema)``; ``strategy.close`` on
    ``crossunder(rsi, ema)``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit
    (not in the source) closes reduce-only when a completed bar's low breaches the
    percentage below the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending; no entry on that path.

    Changelog:
    - 2026-08-17: RSI/EMA still advance under pending orders; pending-gate blocks new
      longs only, not the crossunder close.
    - 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
      exit latch.
    """

    def __init__(self, config: LinregRsiEmaReversalLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lr = int(config.linreg_length)
        self._closes: deque[float] = deque(maxlen=lr)
        self._lr_hist: deque[float] = deque(maxlen=lr + int(config.rsi_length) + 5)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_rsi: float | None = None
        self._prev_ema: float | None = None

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
            rsi_v, ema_v = self._advance(data)
            if rsi_v is not None and ema_v is not None:
                self._prev_rsi = rsi_v
                self._prev_ema = ema_v

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prev_rsi, prev_ema = self._prev_rsi, self._prev_ema
        rsi_v, ema_v = self._advance(bar)
        if rsi_v is not None and ema_v is not None:
            self._prev_rsi = rsi_v
            self._prev_ema = ema_v

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False

        if rsi_v is None or ema_v is None or prev_rsi is None or prev_ema is None:
            return

        cross_up = prev_rsi <= prev_ema and rsi_v > ema_v
        cross_dn = prev_rsi >= prev_ema and rsi_v < ema_v
        long_cond = (
            self.config.use_first_logic and cross_up
        ) or (
            self.config.use_second_logic and rsi_v > ema_v and rsi_v > float(self.config.overbought)
        )
        close = bar.close.as_double()

        if is_long and cross_dn:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not is_long and long_cond and not self._has_pending():
            self._enter(close)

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

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _advance(self, bar: Bar) -> tuple[float | None, float | None]:
        close = bar.close.as_double()
        lr_len = int(self.config.linreg_length)
        self._closes.append(close)
        if len(self._closes) < lr_len:
            return None, None
        lr_val = _linreg(list(self._closes))
        self._lr_hist.append(lr_val)
        self._rsi.update_raw(lr_val)
        if not self._rsi.initialized:
            return None, None
        self._ema.update_raw(float(self._rsi.value))
        if not self._ema.initialized:
            return None, None
        rsi_v = float(self._rsi.value)
        ema_v = float(self._ema.value)
        return rsi_v, ema_v

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._lr_hist.clear()
        self._rsi.reset()
        self._ema.reset()
        self._prev_rsi = None
        self._prev_ema = None
        self._exit_pending = False
