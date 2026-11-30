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


STRATEGY_SLUG = "ohlc4-step-dca-long"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


def ladder_multiplier_sum(volume_scale: float, max_safety_orders: int) -> float:
    """Initial leg plus every safety leg, in units of ``order_fraction``."""
    return 1.0 + sum(volume_scale ** index for index in range(max_safety_orders))


def ohlc4(bar: Bar) -> float:
    return (
        bar.open.as_double()
        + bar.high.as_double()
        + bar.low.as_double()
        + bar.close.as_double()
    ) / 4.0


def safety_threshold(
    *,
    initial_price: float,
    price_deviation_pct: float,
    step_scale: float,
    current_so: int,
) -> float:
    deviation = price_deviation_pct / 100.0
    if step_scale == 1.0:
        return initial_price - initial_price * deviation * step_scale * current_so
    numerator = deviation * (step_scale ** current_so) - deviation
    return initial_price - initial_price * (numerator / (step_scale - 1.0))


class Ohlc4StepDcaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    price_deviation_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 1.0
    safe_order_volume_scale: PositiveFloat = 1.1
    safe_order_step_scale: PositiveFloat = 1.1
    max_safety_orders: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 70.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.001
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.2


class Ohlc4StepDcaLong(Strategy):
    """Long-only OHLC4 geometric-step DCA with average take-profit.

    FMZ index 3056 (基于动态DCA的加密货币量化交易策略-Dynamic-DCA-based-Cryptocurrency-Quantitative-Trading-Strategy.md).
    Executable Pine: initial long on flat using OHLC4; scaled safety buys on geometric price
    steps (1% deviation, step/volume scale 1.1); close all when OHLC4 reaches 1% above average
    entry. Exchange alert/margin/leverage branches omitted. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3. Every leg is sized by the shared
    managed capital-fraction decision against the Runtime exposure snapshot:
    the initial leg is ``order_fraction`` of initial capital x leverage and
    safety leg ``k`` uses the bounded multiplier ``safe_order_volume_scale**(k-1)``
    (replacing the cycle-start-equity ``initial_order_fraction`` /
    ``safety_order_fraction``, which were equal). At most ``max_safety_orders``
    safety legs follow the initial leg, and the static invariant
    ``order_fraction x (1 + sum of multipliers) <= max_total_exposure_fraction``
    is validated. Added ``stop_loss_pct`` loss exit from the actual average fill
    on completed bars (default beyond the deepest default safety level); it, or
    a position without an average entry, cancels open orders and latches
    reduce-only closes until flat.
    """

    def __init__(self, config: Ohlc4StepDcaLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        ladder = config.order_fraction * ladder_multiplier_sum(
            float(config.safe_order_volume_scale), int(config.max_safety_orders),
        )
        if ladder > config.max_total_exposure_fraction + 1e-12:
            raise ValueError("order_fraction x DCA ladder exceeds exposure envelope")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._cycle_active = False
        self._initial_price = 0.0
        self._current_so = 0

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

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_required(bar)):
            self._reset_cycle()
            self._latch_exit()
            return
        if self._has_pending():
            return

        source = ohlc4(bar)
        if source <= 0.0:
            return

        if not is_long:
            self._reset_cycle()
            self._enter_initial(source)
            return

        average_entry = self._average_entry_price()
        if average_entry is None:
            return

        take_profit_level = average_entry * (1.0 + self.config.take_profit_pct / 100.0)
        if source >= take_profit_level:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_cycle()
            return

        if self._current_so <= 0 or self._initial_price <= 0.0:
            return
        if self._current_so > int(self.config.max_safety_orders):
            return

        threshold = safety_threshold(
            initial_price=self._initial_price,
            price_deviation_pct=float(self.config.price_deviation_pct),
            step_scale=float(self.config.safe_order_step_scale),
            current_so=self._current_so,
        )
        if source > threshold:
            return

        scale = float(self.config.safe_order_volume_scale) ** (self._current_so - 1)
        self._enter_safety(source, scale)
        self._current_so += 1

    def _enter_initial(self, price: float) -> None:
        if not self._submit_leg(price, 1.0):
            return
        self._cycle_active = True
        self._initial_price = price
        self._current_so = 1

    def _enter_safety(self, price: float, volume_scale: float) -> None:
        self._submit_leg(price, volume_scale)

    def _submit_leg(self, price: float, multiplier: float) -> bool:
        quantity = self._qty(price, multiplier)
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

    def _stop_required(self, bar: Bar) -> bool:
        return stop_loss_hit(
            1,
            self._average_entry_price(),
            bar.high.as_double(),
            bar.low.as_double(),
            float(self.config.stop_loss_pct),
        )

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _qty(self, price: float, size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                strategy_size_multiplier=size_multiplier,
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _reset_cycle(self) -> None:
        self._cycle_active = False
        self._initial_price = 0.0
        self._current_so = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._reset_cycle()
        self._exit_pending = False
