from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


STRATEGY_SLUG = "sma-stdev-lower-cross-pct-bracket-long"


class SmaStdevLowerCrossPctBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stdev_length: PositiveInt = 20
    stdev_mult: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaStdevLowerCrossPctBracketLong(Strategy):
    """SMA stdev lower-band cross long with percent TP/SL bracket.

    FMZ index 5244 (Adaptive-Standard-Deviation-Breakout-Trading-Strategy-Multi-Period-Optimization-System-Based-on-Dynamic-Volatility.md).
    Long on ``ta.crossover(close, lower_band)`` where bands use SMA plus Pine ``ta.stdev``
    (population / n). Exit at entry +/- take_profit_pct / stop_loss_pct. Long-only.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-20: logic review; long on lower-band cross + percent bracket OK.

    Strategy Refactor V3 (2026-09-26): the single long opening goes only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot (the
    preset account-balance ``notional_fraction`` 0.3 maps to ``leverage x
    order_fraction``). The source take-profit/stop percentages are anchored to the
    actual average fill (not the signal close), so they survive a restart; a hit on a
    completed bar latches (cancel orders, keep closing reduce-only) until flat with
    nothing pending.
    """

    def __init__(self, config: SmaStdevLowerCrossPctBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be between 0.1 and 100")
        if not 0.1 <= config.take_profit_pct < 100.0:
            raise ValueError("take_profit_pct must be between 0.1 and 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.stdev_length) + 1)
        self._prev_close: float | None = None
        self._prev_lower: float | None = None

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
        signals = self._signals(bar)
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        in_position = is_long or self.portfolio.is_net_short(iid)
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if signals is None:
            return
        if in_position:
            if is_long and signals["exit_long"]:
                self.close_all_positions(iid, reduce_only=True)
            return
        if not signals["long"] or self._has_pending():
            return
        self._enter(OrderSide.BUY, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        state = self._advance(bar, trade=True)
        if state is None:
            return None
        return {"long": state["entry"], "short": False, "exit_long": False, "exit_short": False}

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.stdev_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        ma = sum(window) / length
        std_dev = sqrt(sum((x - ma) ** 2 for x in window) / length)
        mult = float(self.config.stdev_mult)
        return ma, ma + std_dev * mult, ma - std_dev * mult

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            return None
        _, _, lower = bands
        entry = False
        if trade and prev_close is not None and prev_lower is not None:
            entry = _crossed_over(prev_close, prev_lower, close, lower)
        self._prev_close = close
        self._prev_lower = lower
        return {"entry": entry}

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source stop/take-profit percentages from the actual average fill (restart-safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        high = bar.high.as_double() * 100.0
        low = bar.low.as_double() * 100.0
        if is_long:
            return low <= entry * (100.0 - sl) or high >= entry * (100.0 + float(self.config.take_profit_pct))
        return high >= entry * (100.0 + sl) or low <= entry * (100.0 - float(self.config.take_profit_pct))

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
        self._closes.clear()
        self._prev_close = None
        self._prev_lower = None
        self._exit_pending = False
