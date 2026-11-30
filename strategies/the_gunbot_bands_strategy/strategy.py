from __future__ import annotations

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
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PRICE_UNIT_SCALE = 100_000_000.0
SOURCE_BAR_MINUTES = 3
SOURCE_BAND_MINUTES = 15
SOURCE_MAX_PYRAMID_ENTRIES = 100
STRATEGY_SLUG = "the-gunbot-bands-strategy"


def stop_loss_hit(side: int, high: float, low: float, average: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar reached the percent stop from the average fill.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if side == 0 or average <= 0.0:
        return False
    if side > 0:
        return low * 100.0 <= average * (100.0 - stop_loss_pct)
    return high * 100.0 >= average * (100.0 + stop_loss_pct)


class GunbotBandsStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the source-compatible three-minute Gunbot Bands strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 15
    multiplier: PositiveFloat = 2.0
    low_bb: float = 25.0
    high_bb: float = 25.0
    trailing_activation_units: float = 0.0
    trailing_stop_units: PositiveFloat = 99999.0
    take_profit_units: PositiveFloat = 99999.0
    stop_loss_units: PositiveFloat = 99999.0
    pyramiding_less: int = 0
    pyramiding_equal: PositiveInt = 1
    pyramiding_greater: PositiveInt = 100
    is_adding: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.09


class GunbotBandsStrategy(Strategy):
    """Trade mean reversion at adjusted Bollinger thresholds with source exits.

    Changelog 2026-09-26: Strategy Refactor V3. Every entry leg (at most the source
    ``SOURCE_MAX_PYRAMID_ENTRIES`` = 100 same-direction entries) is sized by the shared
    managed capital-fraction decision with the Runtime exposure snapshot, which counts
    the open position and reserved opening orders; ``order_fraction`` replaces the fixed
    ``trade_size_units`` quantity of 1.0 SOL (median SOLUSDT daily close 75.065 USDT over
    2026-05-22..2026-08-19 / 100000). The source martingale (``is_adding``) doubles on
    every signal without a bound, so construction rejects it. Reversals close reduce-only
    first and open only after ``on_position_closed`` proves the account flat with nothing
    pending, instead of one netting order. Position direction comes from the actual
    portfolio. ``stop_loss_pct`` from the actual average fill is checked on completed
    bars (the source unit stop is skipped on qualifying-signal bars), and a position
    without recorded entry state (e.g. after a restart) is closed; both cancel open
    orders and latch reduce-only closes until flat.
    """

    def __init__(self, config: GunbotBandsStrategyConfig) -> None:
        super().__init__(config)
        if SOURCE_BAND_MINUTES % SOURCE_BAR_MINUTES != 0:
            raise ValueError("Source band interval must be divisible by the source bar interval")
        if config.is_adding:
            raise ValueError("is_adding is unsupported: the source martingale doubles without a bound")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * SOURCE_MAX_PYRAMID_ENTRIES > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x source maximum entries exceeds exposure envelope")
        if min(config.stop_loss_units, config.trailing_stop_units, config.take_profit_units) < 1.0:
            raise ValueError("stop, trailing and take-profit units must be at least 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        effective_length = config.length * (SOURCE_BAND_MINUTES // SOURCE_BAR_MINUTES)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(effective_length, config.multiplier)
        self._long_run = 0
        self._short_run = 0
        self._last_entry_close: float | None = None
        self._signal_direction = 0
        self._last_high: float | None = None
        self._last_low: float | None = None
        self._entry_count = 0
        self._exit_pending = False
        self._deferred_entry: tuple[int, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicator(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ohlc4 = (
            bar.open.as_double()
            + high
            + low
            + close
        ) / 4.0
        self._update_indicator(close)
        if not self.bollinger.initialized:
            return

        basis = (self.bollinger.upper + self.bollinger.lower) / 2.0
        lower_trigger, upper_trigger = self._adjusted_thresholds(
            basis=basis,
            lower=self.bollinger.lower,
            upper=self.bollinger.upper,
            low_bb=self.config.low_bb,
            high_bb=self.config.high_bb,
        )
        long_signal = ohlc4 < lower_trigger
        short_signal = ohlc4 > upper_trigger
        self._long_run, self._short_run, direction = self._signal_result(
            long_signal=long_signal,
            short_signal=short_signal,
            long_run=self._long_run,
            short_run=self._short_run,
            pyramiding_less=self.config.pyramiding_less,
            pyramiding_equal=self.config.pyramiding_equal,
            pyramiding_greater=self.config.pyramiding_greater,
        )
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        side = self._position_direction()
        missing_state = side != 0 and self._last_entry_close is None
        if direction != 0:
            self._record_signal(direction, close)
        self._update_regime_extreme(high, low)

        stop_now = missing_state or stop_loss_hit(
            side, high, low, self._average_entry(), float(self.config.stop_loss_pct),
        )
        if stop_now or self._exit_pending:
            if self._latch_exit(side != 0) or stop_now:
                return
            side = 0

        if direction != 0:
            self._submit_entry(direction, side, close)
            if side != direction:
                # Entry or reversal bar: the source position is the new signal side, so
                # only its liquidation-call check could apply; it is not evaluated here.
                return

        reason = self._exit_reason(
            position_direction=side,
            signal_direction=direction,
            high=high,
            low=low,
            last_entry_close=self._last_entry_close,
            last_high=self._last_high,
            last_low=self._last_low,
            trailing_activation=self.config.trailing_activation_units / PRICE_UNIT_SCALE,
            trailing_stop=self.config.trailing_stop_units / PRICE_UNIT_SCALE,
            take_profit=self.config.take_profit_units / PRICE_UNIT_SCALE,
            stop_loss=self.config.stop_loss_units / PRICE_UNIT_SCALE,
            leverage=self.config.leverage,
        )
        if reason is not None:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_count = 0

    def _update_indicator(self, close: float) -> None:
        """Feed the close-only source series to the compiled indicator."""
        self.bollinger.update_raw(close, close, close)

    @staticmethod
    def _adjusted_thresholds(
        *,
        basis: float,
        lower: float,
        upper: float,
        low_bb: float,
        high_bb: float,
    ) -> tuple[float, float]:
        """Return the source lower and upper entry thresholds."""
        lower_trigger = lower + (basis - lower) * (low_bb / 100.0)
        upper_trigger = upper - (upper - basis) * (high_bb / 100.0)
        return lower_trigger, upper_trigger

    @staticmethod
    def _signal_result(
        *,
        long_signal: bool,
        short_signal: bool,
        long_run: int,
        short_run: int,
        pyramiding_less: int,
        pyramiding_equal: int,
        pyramiding_greater: int,
    ) -> tuple[int, int, int]:
        """Return updated consecutive counts and direction as -1, 0, or 1."""
        if long_signal:
            long_run += 1
            short_run = 0
        if short_signal:
            long_run = 0
            short_run += 1

        long_condition = long_signal and (
            long_run <= pyramiding_less
            or long_run == pyramiding_equal
            or long_run >= pyramiding_greater
        )
        short_condition = short_signal and (
            short_run <= pyramiding_less
            or short_run == pyramiding_equal
            or short_run >= pyramiding_greater
        )
        if long_condition:
            return long_run, short_run, 1
        if short_condition:
            return long_run, short_run, -1
        return long_run, short_run, 0

    def _record_signal(self, direction: int, close: float) -> None:
        """Update the latest source entry reference (martingale stacking is rejected)."""
        self._last_entry_close = close
        self._signal_direction = direction

    def _submit_entry(self, direction: int, current_direction: int, close: float) -> None:
        """Add a source leg, open from flat, or close first and defer a reversal."""
        if current_direction == direction:
            if self._entry_count >= SOURCE_MAX_PYRAMID_ENTRIES:
                return
            self._open_leg(direction, close)
            return
        if current_direction != 0:
            self._entry_count = 0
            self._deferred_entry = (direction, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._entry_count = 0
        self._open_leg(direction, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, close = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._position_direction() != 0 or self._has_pending():
            return
        self._entry_count = 0
        self._open_leg(direction, close)

    def _open_leg(self, direction: int, close: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        side = OrderSide.BUY if direction == 1 else OrderSide.SELL
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_count += 1

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._entry_count = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else 0.0

    def _update_regime_extreme(self, high: float, low: float) -> None:
        """Track extrema from the latest long or short qualifying signal."""
        if self._signal_direction == 1:
            self._last_high = high if self._last_high is None else max(self._last_high, high)
            self._last_low = None
        elif self._signal_direction == -1:
            self._last_low = low if self._last_low is None else min(self._last_low, low)
            self._last_high = None

    def _position_direction(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    @staticmethod
    def _exit_reason(
        *,
        position_direction: int,
        signal_direction: int,
        high: float,
        low: float,
        last_entry_close: float | None,
        last_high: float | None,
        last_low: float | None,
        trailing_activation: float,
        trailing_stop: float,
        take_profit: float,
        stop_loss: float,
        leverage: float,
    ) -> str | None:
        """Return the first source-ordered exit reason, or None when no exit applies."""
        if position_direction == 0 or last_entry_close is None:
            return None
        if position_direction == 1:
            liquidation = last_entry_close * (1.0 - (0.8 + 0.2 / leverage) / leverage)
            if low <= liquidation:
                return "call"
            if signal_direction != 1 and high >= last_entry_close + take_profit:
                return "take_profit"
            if signal_direction != 1 and low <= last_entry_close - stop_loss:
                return "stop_loss"
            if (
                signal_direction != 1
                and last_high is not None
                and high <= last_high - trailing_stop
                and high >= last_entry_close + trailing_activation
            ):
                return "trailing_stop"
        else:
            liquidation = last_entry_close * (1.0 + (0.78 + 0.2 / leverage) / leverage)
            if high >= liquidation:
                return "call"
            if signal_direction != -1 and low <= last_entry_close - take_profit:
                return "take_profit"
            if signal_direction != -1 and high >= last_entry_close + stop_loss:
                return "stop_loss"
            if (
                signal_direction != -1
                and last_low is not None
                and low >= last_low + trailing_stop
                and low <= last_entry_close - trailing_activation
            ):
                return "trailing_stop"
        return None

    def _qty(self, price: float):
        """Size one leg from the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._long_run = 0
        self._short_run = 0
        self._last_entry_close = None
        self._signal_direction = 0
        self._last_high = None
        self._last_low = None
        self._entry_count = 0
        self._exit_pending = False
        self._deferred_entry = None
