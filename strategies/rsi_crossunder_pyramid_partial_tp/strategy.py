from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-crossunder-pyramid-partial-tp"


def stop_loss_hit(avg_entry: float | None, low: float, pct: float) -> bool:
    """Long percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    return low * 100.0 <= avg_entry * (100.0 - pct)


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._avg_gain = gain
            self._avg_loss = loss
            return None
        self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
        self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
        if self._avg_loss == 0:
            self.value = 100.0 if self._avg_gain > 0 else 0.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))
        return self.value

    def reset(self) -> None:
        self._avg_gain = None
        self._avg_loss = None
        self._previous_close = None
        self.value = None


class RsiCrossunderPyramidPartialTpConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_oversold: PositiveFloat = 28.5
    profit_target_pct: PositiveFloat = 900.0
    max_pyramiding: PositiveInt = 15
    partial_close_pct: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.066
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RsiCrossunderPyramidPartialTp(Strategy):
    """RSI crossunder oversold pyramiding with partial take-profit.

    FMZ index 3875 (多层级RSI交叉回归增仓策略-Multi-Level-RSI-Cross-Under-Regression-Pyramiding-Strategy.md).
    Executable Pine: ``ta.crossunder(rsi, 28.5)`` adds 6.6% equity legs up to 15 times;
    partial close 50% when high reaches entry avg + 900%. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Review 2026-08-17: reset pyramid leg counter when flat.

    Changelog 2026-09-26: Strategy Refactor V3. Each leg is one managed
    ``order_fraction`` of ``initial_capital x leverage`` (replacing the account-balance
    ``leg_fraction``) sized through the shared capital-fraction decision with the
    Runtime exposure snapshot; legs are added across bars only with nothing pending, so
    the snapshot counts every earlier leg, and ``order_fraction x max_pyramiding`` must
    fit the envelope. Added ``stop_loss_pct`` loss exit from the actual average fill on
    completed bars; it (or a position without an average entry, e.g. after a restart)
    cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: RsiCrossunderPyramidPartialTpConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_pyramiding) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_pyramiding exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.partial_close_pct > 100.0:
            raise ValueError("partial_close_pct must not exceed 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._prev_rsi: float | None = None
        self._pyramid_legs = 0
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

        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if not is_long:
            self._pyramid_legs = 0
        signals = self._advance(bar, trade=True)
        if self._exit_pending or (is_long and self._stop_required(bar)):
            self._pyramid_legs = 0
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return

        if is_long:
            avg = self._avg_entry()
            if avg > 0.0:
                target = avg * (1.0 + float(self.config.profit_target_pct) / 100.0)
                if high >= target:
                    self._partial_close(float(self.config.partial_close_pct))
                    return

        if signals["entry"] and self._pyramid_legs < int(self.config.max_pyramiding):
            close = bar.close.as_double()
            if self._enter(close):
                self._pyramid_legs += 1

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        rsi = self._rsi.update(close)
        if rsi is None:
            return None
        entry = False
        if trade and self._prev_rsi is not None:
            oversold = float(self.config.rsi_oversold)
            entry = self._prev_rsi >= oversold and rsi < oversold
        self._prev_rsi = rsi
        return {"entry": entry}

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

    def _stop_required(self, bar: Bar) -> bool:
        avg = self._avg_entry()
        return stop_loss_hit(
            avg if avg > 0.0 else None, bar.low.as_double(), float(self.config.stop_loss_pct),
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
        return False

    def _partial_close(self, pct: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        pos = positions[0]
        raw_qty = float(pos.quantity) * (pct / 100.0)
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(raw_qty, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._pyramid_legs = 0
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )
        if quantity.as_double() >= float(pos.quantity) * 0.99:
            self._pyramid_legs = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """Size one leg from the Runtime snapshot; earlier legs are filled gross exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
        self._rsi.reset()
        self._prev_rsi = None
        self._pyramid_legs = 0
        self._exit_pending = False
