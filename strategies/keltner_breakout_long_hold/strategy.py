from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "keltner-breakout-long-hold"


class KeltnerBreakoutLongHoldConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the FMZ hourly strategy defaults.

    The legacy fixed 600 USDT ``order_notional`` is replaced by managed sizing:
    ``initial_capital * leverage * order_fraction`` opening notional.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    channel_period: PositiveInt = 80
    channel_multiplier: PositiveFloat = 3.0
    volume_multiplier: PositiveFloat = 1.5
    entry_reference_offset: PositiveFloat = 10.0
    stop_loss_fraction: PositiveFloat = 0.06
    profit_hold_fraction: PositiveFloat = 0.10
    crash_fraction: PositiveFloat = 0.10
    crash_lookback_bars: PositiveInt = 24
    stop_loss_pct: PositiveFloat = 6.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.72


class KeltnerBreakoutLongHold(Strategy):
    """Long-only hourly Keltner breakout with the FMZ exit lifecycle.

    The entry reference intentionally equals the signal close plus ten quote
    units because the source uses that value instead of the actual fill price.
    Once the profitable moving-average branch selects permanent holding, the
    source function terminates and leaves the spot position open. This port
    models that behavior by disabling all later signal management. An added
    ``stop_loss_pct`` backstop from the actual average fill stays active in
    every state (including permanent holding and restarts) and latches a
    reduce-only exit until the account is flat with no pending orders.
    """

    def __init__(self, config: KeltnerBreakoutLongHoldConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        for name, value in (
            ("stop_loss_fraction", config.stop_loss_fraction),
            ("profit_hold_fraction", config.profit_hold_fraction),
            ("crash_fraction", config.crash_fraction),
        ):
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be between zero and one")
        if config.stop_loss_fraction < 0.001:
            raise ValueError("stop_loss_fraction must be at least 0.001")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history_size = max(config.channel_period + 1, config.crash_lookback_bars, 5)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._volumes: deque[float] = deque(maxlen=5)
        self._close_seed: deque[float] = deque(maxlen=config.channel_period)
        self._range_seed: deque[float] = deque(maxlen=config.channel_period)
        self._close_ema: float | None = None
        self._range_ema: float | None = None
        self._previous_close: float | None = None
        self._entry_reference: float | None = None
        self._management_disabled = False
        self._exit_pending = False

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

        entry_signal, moving_average, crash_reference = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        # The backstop runs before the permanent-hold and pending-order guards.
        if self._exit_pending or (is_long and self._stop_breached(bar.low.as_double())):
            self._latch_risk_exit(is_long)
            return
        if self._management_disabled or self._has_pending():
            return

        close = bar.close.as_double()
        if not is_long:
            if entry_signal:
                self._enter(close)
            return

        action = self._exit_action(close, moving_average, crash_reference)
        if action == "hold_forever":
            self._management_disabled = True
            self.log.info("Profit threshold reached; position management is permanently disabled")
        elif action is not None:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _stop_breached(self, low: float) -> bool:
        """Return whether the completed bar traded through the backstop from the actual fill."""
        entry = self._average_entry()
        if entry is None:
            # Position reported without an average entry: fail safe to exit.
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_risk_exit(self, is_long: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._entry_reference = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _advance(self, bar: Bar) -> tuple[bool, float | None, float | None]:
        """Advance indicators and return entry, channel EMA, and lookback close."""
        return self._advance_values(
            close=bar.close.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            volume=bar.volume.as_double(),
        )

    def _advance_values(
        self,
        close: float,
        high: float,
        low: float,
        volume: float,
    ) -> tuple[bool, float | None, float | None]:
        """Update TA-Lib-style EMAs and return the current signal snapshot."""
        self._close_ema = self._update_ema(close, self._close_seed, self._close_ema)
        if self._previous_close is not None:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
            self._range_ema = self._update_ema(true_range, self._range_seed, self._range_ema)
        self._previous_close = close
        self._closes.append(close)
        self._volumes.append(volume)

        crash_reference = (
            list(self._closes)[-self.config.crash_lookback_bars]
            if len(self._closes) >= self.config.crash_lookback_bars
            else None
        )
        if self._close_ema is None or self._range_ema is None or len(self._volumes) < 5:
            return False, self._close_ema, crash_reference

        volumes = list(self._volumes)
        volume_breakout = volumes[-1] + volumes[-2] > self.config.volume_multiplier * (
            volumes[-4] + volumes[-5]
        )
        upper = self._close_ema + self.config.channel_multiplier * self._range_ema
        return close > upper and volume_breakout, self._close_ema, crash_reference

    def _update_ema(
        self,
        value: float,
        seed: deque[float],
        current: float | None,
    ) -> float | None:
        """Update an EMA seeded by an SMA, matching TA-Lib initialization."""
        if current is None:
            seed.append(value)
            if len(seed) < self.config.channel_period:
                return None
            return sum(seed) / self.config.channel_period
        alpha = 2.0 / (self.config.channel_period + 1.0)
        return alpha * value + (1.0 - alpha) * current

    def _exit_action(
        self,
        close: float,
        moving_average: float | None,
        crash_reference: float | None,
    ) -> str | None:
        """Return the first FMZ exit action in source-code priority order."""
        reference = self._entry_reference
        if reference is None:
            return None
        if close <= reference * (1.0 - self.config.stop_loss_fraction):
            return "stop_loss"
        if (
            crash_reference is not None
            and close >= reference * (1.0 + self.config.profit_hold_fraction)
            and close <= crash_reference * (1.0 - self.config.crash_fraction)
        ):
            return "crash"
        if moving_average is None or close >= moving_average:
            return None
        if close > reference * (1.0 + self.config.profit_hold_fraction):
            return "hold_forever"
        return "moving_average"

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, signal_close: float) -> None:
        quantity = self._quantity(signal_close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                reduce_only=False,
            )
        )
        self._entry_reference = signal_close + self.config.entry_reference_offset

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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
        self._volumes.clear()
        self._close_seed.clear()
        self._range_seed.clear()
        self._close_ema = None
        self._range_ema = None
        self._previous_close = None
        self._entry_reference = None
        self._management_disabled = False
        self._exit_pending = False
