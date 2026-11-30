from __future__ import annotations

from datetime import datetime, timedelta, timezone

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-vwap-cbc-reversal"


class EmaVwapCbcReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 9
    middle_ema_period: PositiveInt = 20
    slow_ema_period: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class EmaVwapCbcReversal(Strategy):
    """Trade EMA and session-VWAP alignment on CBC state flips.

    CBC follows the Pine implementation rather than its prose description: the
    state turns bullish when a close exceeds the previous bar high and bearish
    when a close falls below the previous bar low. A reverse CBC flip closes an
    open position without reversing on the same bar. The source has no stop-loss
    or take-profit orders.

    Strategy Refactor V3 (2026-09-26): openings go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot, and only when flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price (derived from the position, so it also covers a restart), then
    latches (cancel open orders, keep closing) until flat with nothing pending. A net
    position without a strategy position record is closed through the same latch.
    """

    def __init__(self, config: EmaVwapCbcReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self._middle_ema = ExponentialMovingAverage(config.middle_ema_period)
        self._slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._cbc = False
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_condition, short_condition, cbc_long, cbc_short = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit():
                return
            is_long = is_short = False
        if self._has_pending():
            return

        # Pine closes on a reverse CBC flip and cannot reverse on that same bar.
        if (is_long and cbc_short) or (is_short and cbc_long):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        close = bar.close.as_double()
        if not is_long and not is_short:
            if long_condition:
                self._enter(OrderSide.BUY, close)
            elif short_condition:
                self._enter(OrderSide.SELL, close)

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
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

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool]:
        return self._advance_values(
            ts_event=bar.ts_event,
            close=bar.close.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            volume=bar.volume.as_double(),
        )

    def _advance_values(
        self,
        *,
        ts_event: int,
        close: float,
        high: float,
        low: float,
        volume: float,
    ) -> tuple[bool, bool, bool, bool]:
        """Advance indicators and return long, short, bullish-flip, bearish-flip."""
        session_date = datetime.fromtimestamp(ts_event / 1_000_000_000, timezone.utc).date()
        if session_date != self._session_date:
            self._session_date = session_date
            self._session_pv = 0.0
            self._session_volume = 0.0
        self._session_pv += close * volume
        self._session_volume += volume
        vwap = self._session_pv / self._session_volume if self._session_volume > 0.0 else close

        self._fast_ema.update_raw(close)
        self._middle_ema.update_raw(close)
        self._slow_ema.update_raw(close)

        previous_cbc = self._cbc
        if self._previous_high is not None and self._previous_low is not None:
            if self._cbc and close < self._previous_low:
                self._cbc = False
            elif not self._cbc and close > self._previous_high:
                self._cbc = True
        cbc_long = self._cbc and not previous_cbc
        cbc_short = not self._cbc and previous_cbc

        indicators_ready = self._fast_ema.initialized and self._middle_ema.initialized
        long_condition = bool(
            indicators_ready
            and cbc_long
            and close > vwap
            and self._fast_ema.value > self._middle_ema.value
            and self._fast_ema.value > vwap
            and self._middle_ema.value > vwap
        )
        short_condition = bool(
            indicators_ready
            and cbc_short
            and close < vwap
            and self._fast_ema.value < self._middle_ema.value
            and self._fast_ema.value < vwap
            and self._middle_ema.value < vwap
        )
        self._previous_high = high
        self._previous_low = low
        return long_condition, short_condition, cbc_long, cbc_short

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self._exit_pending = False
        self._fast_ema.reset()
        self._middle_ema.reset()
        self._slow_ema.reset()
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._previous_high = None
        self._previous_low = None
        self._cbc = False
