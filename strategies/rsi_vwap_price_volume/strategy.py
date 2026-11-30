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


NANOSECONDS_PER_DAY = 86_400_000_000_000
STRATEGY_SLUG = "rsi-vwap-price-volume"


def crossed_over(previous: float | None, current: float, threshold: float) -> bool:
    """Return whether a value crossed from at-or-below to above a threshold."""
    return previous is not None and previous <= threshold < current


def crossed_under(previous: float | None, current: float, threshold: float) -> bool:
    """Return whether a value crossed from at-or-above to below a threshold."""
    return previous is not None and previous >= threshold > current


class SessionVwap:
    """Calculate source-price VWAP with a reset at each UTC session boundary."""

    def __init__(self) -> None:
        self._session: int | None = None
        self._price_volume = 0.0
        self._volume = 0.0

    def update(self, price: float, volume: float, ts_init: int) -> float:
        """Consume one bar and return its session-to-date VWAP."""
        session = ts_init // NANOSECONDS_PER_DAY
        if session != self._session:
            self._session = session
            self._price_volume = 0.0
            self._volume = 0.0
        self._price_volume += price * volume
        self._volume += volume
        return self._price_volume / self._volume if self._volume > 0.0 else price


class WilderRsi:
    """Incrementally calculate Pine-compatible Wilder RSI values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous: float | None = None
        self.gains: deque[float] = deque(maxlen=period)
        self.losses: deque[float] = deque(maxlen=period)
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one value and return RSI after the required deltas exist."""
        if self.previous is None:
            self.previous = value
            return None
        change = value - self.previous
        self.previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return None
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
        else:
            self.average_gain = ((self.average_gain * (self.period - 1)) + gain) / self.period
            self.average_loss = ((self.average_loss * (self.period - 1)) + loss) / self.period
        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 50.0
        strength = self.average_gain / self.average_loss
        return 100.0 - (100.0 / (1.0 + strength))


def decide_signal(
    previous_rsi: float | None,
    current_rsi: float,
    oversold: float,
    overbought: float,
    long_only: bool,
) -> str | None:
    """Return the Pine entry or long-only exit signal for a completed bar."""
    if crossed_over(previous_rsi, current_rsi, oversold):
        return "enter_long"
    if crossed_under(previous_rsi, current_rsi, overbought):
        return "exit_long" if long_only else "enter_short"
    return None


def exit_reason(
    *,
    is_long: bool,
    is_short: bool,
    low: float,
    high: float,
    latest_entry_price: float | None,
    average_entry_price: float | None,
    stop_loss_pct: float,
    take_profit_pct: float,
    stop_loss_active: bool,
    take_profit_active: bool,
) -> str | None:
    """Return the first active Pine-style protective exit touched by a bar."""
    if is_long and latest_entry_price is not None:
        if stop_loss_active and low * 100.0 <= latest_entry_price * (100.0 - stop_loss_pct):
            return "stop_loss"
        if (
            take_profit_active
            and average_entry_price is not None
            and high >= average_entry_price * (1.0 + take_profit_pct / 100.0)
        ):
            return "take_profit"
    if is_short and latest_entry_price is not None:
        if stop_loss_active and high * 100.0 >= latest_entry_price * (100.0 + stop_loss_pct):
            return "stop_loss"
        if (
            take_profit_active
            and average_entry_price is not None
            and low <= average_entry_price * (1.0 - take_profit_pct / 100.0)
        ):
            return "take_profit"
    return None


def leg_fraction(order_fraction: float, increment: float, entry_index: int) -> float:
    """Return the capital fraction of one pyramid leg (source cash ladder)."""
    return order_fraction + increment * entry_index


def ladder_fraction(order_fraction: float, increment: float, max_entries: int) -> float:
    """Return the summed fraction of all source-bounded pyramid legs."""
    return sum(leg_fraction(order_fraction, increment, index) for index in range(max_entries))


class RsiVwapPriceVolumeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for RSI reversals calculated from session VWAP."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 17
    oversold: PositiveFloat = 19.0
    overbought: PositiveFloat = 80.0
    max_entries: PositiveInt = 5
    stop_loss_active: bool = True
    stop_loss_pct: PositiveFloat = 7.5
    take_profit_active: bool = False
    take_profit_pct: PositiveFloat = 10.0
    long_only: bool = True
    order_fraction_increment: float = 0.005
    start_time_ns: int = 1_546_300_800_000_000_000
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class RsiVwapPriceVolumeStrategy(Strategy):
    """Trade RSI crossings of session VWAP with pyramiding and protective exits.

    Changelog 2026-09-26: Strategy Refactor V3. The source cash ladder
    (``initial_cash + cash_increment x entries``, at most ``max_entries`` legs) maps to
    ``order_fraction + order_fraction_increment x entries`` of ``initial_capital x
    leverage``; every leg is sized through the shared capital-fraction decision with the
    Runtime exposure snapshot (one leg per bar), and the summed ladder must fit the
    exposure envelope. The source percent stop from the latest entry is mandatory, is
    compared scaled by 100, takes priority over a same-bar entry signal, rebuilds from
    the actual average entry after a restart, and latches reduce-only closes until flat
    with nothing pending. A reversal (``long_only`` false) closes reduce-only first and
    opens only from ``on_position_closed`` once flat.
    """

    def __init__(self, config: RsiVwapPriceVolumeConfig) -> None:
        super().__init__(config)
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be less than overbought")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction_increment < 0.0:
            raise ValueError("order_fraction_increment must not be negative")
        if (
            ladder_fraction(config.order_fraction, config.order_fraction_increment, config.max_entries)
            > config.max_total_exposure_fraction
        ):
            raise ValueError("pyramid ladder exceeds exposure envelope")
        if not config.stop_loss_active:
            raise ValueError("stop_loss_active must be true: the percent stop is the loss exit")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self._vwap = SessionVwap()
        self._rsi = WilderRsi(config.rsi_period)
        self._previous_rsi: float | None = None
        self._side: OrderSide | None = None
        self._entry_count = 0
        self._latest_entry_price: float | None = None
        self._total_cash = 0.0
        self._total_quantity = 0.0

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
            self._process_bar(data, submit_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, submit_orders=True)

    def _process_bar(self, bar: Bar, *, submit_orders: bool) -> None:
        close = bar.close.as_double()
        vwap = self._vwap.update(close, bar.volume.as_double(), bar.ts_init)
        current_rsi = self._rsi.update(vwap)
        if current_rsi is None:
            return
        signal = decide_signal(
            self._previous_rsi,
            current_rsi,
            self.config.oversold,
            self.config.overbought,
            self.config.long_only,
        )
        self._previous_rsi = current_rsi
        if not submit_orders or bar.ts_event <= self.config.start_time_ns:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        side = self._current_side()
        if self._exit_pending or (side != 0 and self._stop_required(side, bar)):
            if self._latch_exit(side != 0):
                return
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        # The stop is handled above; this remaining check is the optional take-profit.
        protective_exit = exit_reason(
            is_long=is_long,
            is_short=is_short,
            low=bar.low.as_double(),
            high=bar.high.as_double(),
            latest_entry_price=self._latest_entry_price,
            average_entry_price=self._average_entry_price(),
            stop_loss_pct=self.config.stop_loss_pct,
            take_profit_pct=self.config.take_profit_pct,
            stop_loss_active=False,
            take_profit_active=self.config.take_profit_active,
        )
        if protective_exit is not None and signal not in {"enter_long", "enter_short"}:
            self._exit_position()
            return
        if signal == "exit_long" and is_long:
            self._exit_position()
        elif signal == "enter_long":
            self._enter(OrderSide.BUY, close, is_long=is_long, is_short=is_short)
        elif signal == "enter_short":
            self._enter(OrderSide.SELL, close, is_long=is_long, is_short=is_short)

    def _average_entry_price(self) -> float | None:
        if self._total_quantity <= 0.0:
            return None
        return self._total_cash / self._total_quantity

    def _enter(self, side: OrderSide, price: float, *, is_long: bool, is_short: bool) -> None:
        same_side = (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short)
        if same_side and self._entry_count >= self.config.max_entries:
            return
        if (side == OrderSide.BUY and is_short) or (side == OrderSide.SELL and is_long):
            # Close reduce-only first; the new side opens from on_position_closed once flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_position_state()
            return
        if not same_side and self._has_pending():
            return
        self._open_leg(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._current_side() != 0 or self._has_pending():
            return
        self._open_leg(side, price)

    def _open_leg(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price, self._entry_count)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._side = side
        self._entry_count += 1
        self._latest_entry_price = price
        self._total_cash += price * float(quantity)
        self._total_quantity += float(quantity)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _stop_required(self, side: int, bar: Bar) -> bool:
        """Source stop from the latest entry; rebuilt from the actual average after restart."""
        reference = self._latest_entry_price
        if reference is None:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            reference = float(positions[0].avg_px_open) if positions else None
        if reference is None or reference <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if side > 0:
            return bar.low.as_double() * 100.0 <= reference * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= reference * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._reset_position_state()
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

    def _qty(self, price: float, entry_index: int = 0):
        """Size one pyramid leg from the Runtime snapshot; never assume flat exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=leg_fraction(c.order_fraction, c.order_fraction_increment, entry_index),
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
                "entry_index": entry_index,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _exit_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._reset_position_state()

    def _reset_position_state(self) -> None:
        self._side = None
        self._entry_count = 0
        self._latest_entry_price = None
        self._total_cash = 0.0
        self._total_quantity = 0.0

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._vwap = SessionVwap()
        self._rsi = WilderRsi(self.config.rsi_period)
        self._previous_rsi = None
        self._reset_position_state()
        self._exit_pending = False
        self._deferred_entry = None
