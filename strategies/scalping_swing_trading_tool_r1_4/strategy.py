from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "scalping-swing-trading-tool-r1-4"


class ScalpingSwingTradingToolR14Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pac_length: PositiveInt = 10
    filter_trend_ema: bool = True
    warmup_days: PositiveInt = 16
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class ScalpingSwingTradingToolR14(Strategy):
    """Trade two-hour PAC breakouts with the source intraday EMA filter.

    FMZ strategy 365642 enters long when a bullish bar crosses above the
    upper EMA price-action channel and enters short on the mirrored lower
    channel cross. Opposite entries replace the current position. The Pine
    source has no independent exit, stop-loss, or take-profit rule.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A signal against an open position closes reduce-only first and
    opens only in ``on_position_closed`` once flat with nothing pending. The source has no
    loss exit, so V3 adds ``stop_loss_pct`` from the actual average entry (also after a
    restart); a net position without a strategy position record is closed. Risk exits
    cancel open orders and latch reduce-only closes until actually flat with nothing
    pending (no entry on that path).
    """

    _TREND_EMA_LENGTH = 180

    def __init__(self, config: ScalpingSwingTradingToolR14Config) -> None:
        super().__init__(config)
        if config.pac_length < 2:
            raise ValueError("pac_length must be at least 2")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pac_center = ExponentialMovingAverage(int(config.pac_length))
        self._pac_upper = ExponentialMovingAverage(int(config.pac_length))
        self._pac_lower = ExponentialMovingAverage(int(config.pac_length))
        self._trend_ema = ExponentialMovingAverage(self._TREND_EMA_LENGTH)
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        long_signal, short_signal = signals
        if self._has_pending() or (not long_signal and not short_signal):
            return
        close = bar.close.as_double()
        if long_signal:
            if is_short:
                self._flip(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_signal:
            if is_long:
                self._flip(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)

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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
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

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        open_price = bar.open.as_double()
        high_price = bar.high.as_double()
        low_price = bar.low.as_double()
        close_price = bar.close.as_double()

        self._pac_center.update_raw(close_price)
        self._pac_upper.update_raw(high_price)
        self._pac_lower.update_raw(low_price)
        self._trend_ema.update_raw(close_price)

        long_signal = False
        short_signal = False
        pac_ready = self._pac_center.initialized and self._pac_upper.initialized and self._pac_lower.initialized
        trend_ready = self._trend_ema.initialized
        if pac_ready and (trend_ready or not self.config.filter_trend_ema):
            long_signal, short_signal = self.evaluate_signal(
                open_price=open_price,
                close_price=close_price,
                pac_center=float(self._pac_center.value),
                pac_upper=float(self._pac_upper.value),
                pac_lower=float(self._pac_lower.value),
                trend_ema=float(self._trend_ema.value),
                previous_close=self._previous_close,
                previous_upper=self._previous_upper,
                previous_lower=self._previous_lower,
                filter_trend_ema=self.config.filter_trend_ema,
            )

        if pac_ready:
            self._previous_close = close_price
            self._previous_upper = float(self._pac_upper.value)
            self._previous_lower = float(self._pac_lower.value)
        return long_signal, short_signal

    @staticmethod
    def evaluate_signal(
        *,
        open_price: float,
        close_price: float,
        pac_center: float,
        pac_upper: float,
        pac_lower: float,
        trend_ema: float,
        previous_close: float | None,
        previous_upper: float | None,
        previous_lower: float | None,
        filter_trend_ema: bool,
    ) -> tuple[bool, bool]:
        """Return the source-equivalent ``(long_signal, short_signal)`` pair."""
        if previous_close is None or previous_upper is None or previous_lower is None:
            return False, False
        long_signal = (
            close_price > open_price
            and close_price > pac_upper
            and previous_close < previous_upper
            and (not filter_trend_ema or pac_center > trend_ema)
        )
        short_signal = (
            close_price < open_price
            and close_price < pac_lower
            and previous_close > previous_lower
            and (not filter_trend_ema or pac_center < trend_ema)
        )
        return long_signal, short_signal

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pac_center.reset()
        self._pac_upper.reset()
        self._pac_lower.reset()
        self._trend_ema.reset()
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
        self._exit_pending = False
        self._deferred_entry = None
