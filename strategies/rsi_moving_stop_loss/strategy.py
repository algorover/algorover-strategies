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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-moving-stop-loss"


def stop_loss_hit(avg_entry: float | None, low: float, pct: float) -> bool:
    """Long percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    return low * 100.0 <= avg_entry * (100.0 - pct)


def source_signals(
    previous_close: float,
    close: float,
    rsi_value: float,
    rsi_sell_level: float,
) -> tuple[bool, bool]:
    """Return the source entry and exit signals for a completed bar.

    The three source buy thresholds are nested. With Pine's default pyramiding
    setting, they reduce to one long entry signal at the highest threshold.
    """

    enter_long = previous_close > close and rsi_value <= 20.0
    exit_long = rsi_value > rsi_sell_level
    return enter_long, exit_long


def source_entry_stop_price(close: float, stop_percentage: float) -> float:
    """Return the stop-entry price encoded by the FMZ Pine source."""

    return close * stop_percentage / 100.0


class RsiMovingStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 12
    rsi_sell_level: PositiveFloat = 83.0
    stop_percentage: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.98


class RsiMovingStopLoss(Strategy):
    """Long-only RSI strategy ported from FMZ strategy 439063.

    The Pine source places a long stop-entry at five percent of the signal
    close. Since that price is already below the market, Pine activates the
    order immediately. A market entry preserves that effective bar behavior.
    The source's apparent stop-loss expression is commented out, so positions
    exit only when RSI rises strictly above the configured sell level.

    The port compares the Nautilus RSI value (0-1 scale) with the source's
    0-100 levels; that signal logic is kept unchanged (see Manifest limitations).

    Changelog 2026-09-26: Strategy Refactor V3. The account-balance
    ``notional_fraction`` is a managed ``order_fraction`` of ``initial_capital x
    leverage`` sized through the shared capital-fraction decision with the Runtime
    exposure snapshot. Added ``stop_loss_pct`` loss exit from the actual average fill
    on completed bars; it (or a position without an average entry, e.g. after a
    restart) cancels open orders and latches reduce-only closes until flat, with no
    entry on that path.
    """

    def __init__(self, config: RsiMovingStopLossConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.stop_percentage < 100.0:
            raise ValueError("stop_percentage must be at least 0.1 and below 100")
        if config.rsi_sell_level > 100.0:
            raise ValueError("rsi_sell_level must be less than or equal to 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._previous_close: float | None = None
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
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        if self._exit_pending or (is_long and self._stop_required(bar)):
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None:
            return
        enter_long, exit_long = signals
        if is_long and exit_long:
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if enter_long and not is_long and not self._has_pending_orders():
            close = bar.close.as_double()
            quantity = self._quantity(close)
            if quantity is not None:
                self.submit_order(
                    self.order_factory.market(
                        instrument_id=instrument_id,
                        order_side=OrderSide.BUY,
                        quantity=quantity,
                    ),
                )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        previous_close = self._previous_close
        self._rsi.update_raw(close)
        self._previous_close = close
        if previous_close is None or not self._rsi.initialized:
            return None
        if not trade:
            return False, False
        return source_signals(
            previous_close,
            close,
            float(self._rsi.value),
            float(self.config.rsi_sell_level),
        )

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(avg, bar.low.as_double(), float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime snapshot; never assume flat exposure."""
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
        self._previous_close = None
        self._exit_pending = False
