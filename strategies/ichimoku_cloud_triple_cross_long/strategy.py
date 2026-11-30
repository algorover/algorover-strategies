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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-cloud-triple-cross-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class IchimokuCloudTripleCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_length: PositiveInt = 2
    base_length: PositiveInt = 4
    lead_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class IchimokuCloudTripleCrossLong(Strategy):
    """Ichimoku base and lead-A cross long with symmetric close.

    FMZ index 4150 (Multi-Dimensional-Ichimoku-Cloud-Price-Breakthrough-Trend-Confirmation-Trading-Strategy.md).
    Pine buy when ``crossover(close, baseLine)`` and ``crossover(close, leadLineA)`` with
    ``close > conversionLine``; sell closes long on mirrored crossunders. Lead lines for
    signals use unshifted ``leadLineA``. Source ``period: 10m`` unsupported →
    ``1-HOUR-LAST-EXTERNAL``; lengths scaled ``round(pine * 10/60)`` (9→2, 26→4, 52→9).

    Managed runtime contract (V3): one long netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The added
    ``stop_loss_pct`` is checked from the actual average fill on completed bars;
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuCloudTripleCrossLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._typical_sma_conv = SimpleMovingAverage(int(config.conversion_length))
        self._typical_sma_base = SimpleMovingAverage(int(config.base_length))
        self._typical_sma_lead = SimpleMovingAverage(int(config.lead_length))
        self._prev_close: float | None = None
        self._prev_base: float | None = None
        self._prev_lead_a: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if self._exit_pending or self._stop_breached(bar):
            self._advance(bar=bar, trade=False)
            self._run_exit_latch()
            return
        signals = self._advance(bar=bar, trade=True)
        if signals is None or self._has_pending():
            return
        buy_sig, sell_sig = signals
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        close = bar.close.as_double()
        if buy_sig and not is_long:
            self._enter(OrderSide.BUY, close)
        elif sell_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, *, bar: Bar, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        typical = (high + low) / 2.0

        self._typical_sma_conv.update_raw(typical)
        self._typical_sma_base.update_raw(typical)
        self._typical_sma_lead.update_raw(typical)

        if (
            not self._typical_sma_conv.initialized
            or not self._typical_sma_base.initialized
            or not self._typical_sma_lead.initialized
        ):
            return None

        conversion = self._typical_sma_conv.value
        base = self._typical_sma_base.value
        lead_a = (conversion + base) / 2.0

        buy_sig = False
        sell_sig = False
        prev_close = self._prev_close
        prev_base = self._prev_base
        prev_lead_a = self._prev_lead_a
        if trade and prev_close is not None and prev_base is not None and prev_lead_a is not None:
            buy_sig = (
                _crossed_over(prev_close, prev_base, close, base)
                and _crossed_over(prev_close, prev_lead_a, close, lead_a)
                and close > conversion
            )
            sell_sig = (
                _crossed_under(prev_close, prev_base, close, base)
                and _crossed_under(prev_close, prev_lead_a, close, lead_a)
                and close < conversion
            )

        self._prev_close = close
        self._prev_base = base
        self._prev_lead_a = lead_a
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ V3 order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(
            self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        ) + list(self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id))

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ V3 risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _run_exit_latch(self) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()

    # ------------------------------------------------------------ V3 openings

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

    def _qty(self, price: float) -> Quantity | None:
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
        self._typical_sma_conv.reset()
        self._typical_sma_base.reset()
        self._typical_sma_lead.reset()
        self._prev_close = None
        self._prev_base = None
        self._prev_lead_a = None
        self._exit_pending = False
