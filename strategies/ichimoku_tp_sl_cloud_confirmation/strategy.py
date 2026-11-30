"""FMZ Ichimoku trend strategy using completed daily bars."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ichimoku-tp-sl-cloud-confirmation"


@dataclass(frozen=True)
class IchimokuSignal:
    """Return structure for one completed bar signal evaluation."""

    bullish: bool
    bearish: bool


def donchian_midpoint(highs: list[float], lows: list[float], period: int) -> float:
    """Return the midpoint of the highest high and lowest low in the window."""
    return (max(highs[-period:]) + min(lows[-period:])) / 2.0


def evaluate_ichimoku_signal(
    *,
    highs: list[float],
    lows: list[float],
    closes: list[float],
    tenkan_period: int,
    kijun_period: int,
    senkou_b_period: int,
    chikou_offset: int,
    senkou_offset: int,
    wait_for_cloud: bool,
) -> IchimokuSignal | None:
    """Evaluate the FMZ conditions and return both directional flags.

    The source compares price with cloud values displaced into the current bar,
    while cloud-color confirmation uses the undisplaced current spans.
    """
    cloud_lag = senkou_offset - 1
    chikou_lag = chikou_offset - 1
    required = max(senkou_b_period + cloud_lag, chikou_lag + 1)
    if len(closes) < required:
        return None

    tenkan = donchian_midpoint(highs, lows, tenkan_period)
    kijun = donchian_midpoint(highs, lows, kijun_period)
    senkou_a = (tenkan + kijun) / 2.0
    senkou_b = donchian_midpoint(highs, lows, senkou_b_period)

    displaced_end = len(closes) - cloud_lag
    displaced_highs = highs[:displaced_end]
    displaced_lows = lows[:displaced_end]
    displaced_tenkan = donchian_midpoint(displaced_highs, displaced_lows, tenkan_period)
    displaced_kijun = donchian_midpoint(displaced_highs, displaced_lows, kijun_period)
    displaced_senkou_a = (displaced_tenkan + displaced_kijun) / 2.0
    displaced_senkou_b = donchian_midpoint(
        displaced_highs,
        displaced_lows,
        senkou_b_period,
    )
    cloud_high = max(displaced_senkou_a, displaced_senkou_b)
    cloud_low = min(displaced_senkou_a, displaced_senkou_b)

    bullish = (
        tenkan > kijun
        and closes[-1] > closes[-1 - chikou_lag]
        and closes[-1] > cloud_high
    )
    bearish = (
        tenkan < kijun
        and closes[-1] < closes[-1 - chikou_lag]
        and closes[-1] < cloud_low
    )
    if wait_for_cloud:
        bullish = bullish and senkou_a > senkou_b
        bearish = bearish and senkou_a < senkou_b
    return IchimokuSignal(bullish=bullish, bearish=bearish)


def protective_exit(
    *,
    is_long: bool,
    average_entry: float,
    bar_high: float,
    bar_low: float,
    use_stop_loss: bool,
    stop_loss_pct: float,
    use_take_profit: bool,
    take_profit_pct: float,
) -> str | None:
    """Return STOP, TAKE_PROFIT, or None from the source percentage levels.

    When both levels occur in one completed bar, STOP is returned first as the
    deterministic conservative interpretation of unavailable intrabar order.
    Comparisons are scaled by 100 so exact percentage boundaries are not missed.
    """
    if is_long:
        stop_hit = bar_low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
        take_hit = bar_high * 100.0 >= average_entry * (100.0 + take_profit_pct)
    else:
        stop_hit = bar_high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
        take_hit = bar_low * 100.0 <= average_entry * (100.0 - take_profit_pct)
    if use_stop_loss and stop_hit:
        return "STOP"
    if use_take_profit and take_hit:
        return "TAKE_PROFIT"
    return None


class IchimokuTpSlCloudConfirmationStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ strategy inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 26
    senkou_b_period: PositiveInt = 52
    chikou_offset: PositiveInt = 26
    senkou_offset: PositiveInt = 26
    enable_long: bool = True
    enable_short: bool = True
    wait_for_cloud: bool = True
    use_short_stop_loss: bool = True
    short_stop_loss_pct: PositiveFloat = 5.0
    use_long_stop_loss: bool = True
    long_stop_loss_pct: PositiveFloat = 5.0
    use_short_take_profit: bool = True
    short_take_profit_pct: PositiveFloat = 20.0
    use_long_take_profit: bool = True
    long_take_profit_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 77
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.23


class IchimokuTpSlCloudConfirmationStrategy(Strategy):
    """Follow the FMZ long-short state machine with cloud confirmation.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; ``order_fraction`` replaces the legacy fixed 1 ETH quantity.
    A state flip closes the opposite position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders. The source
    percentage stop (from the actual average entry, rebuilt every bar) cannot be disabled;
    a stop breach, or a net position without a strategy position record, cancels open
    orders and latches reduce-only closes until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    mandatory stop and exit latch.
    """

    def __init__(self, config: IchimokuTpSlCloudConfirmationStrategyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not (config.use_long_stop_loss and config.use_short_stop_loss):
            raise ValueError("stop losses must stay enabled (V3 loss exit)")
        for pct in (config.long_stop_loss_pct, config.short_stop_loss_pct):
            if not 0.1 <= pct < 100:
                raise ValueError("stop loss percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._in_long_state = False
        self._exit_pending = False
        self._deferred_entry: OrderSide | None = None
        self._reset_history()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._append_bar(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signal = self._current_signal()
        open_long = open_short = False
        if signal is not None:
            open_long = signal.bullish and not self._in_long_state
            open_short = signal.bearish and self._in_long_state
            if open_long:
                self._in_long_state = True
            if open_short:
                self._in_long_state = False

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_kind = self._protective_exit_kind(bar, is_long=is_long) if in_position else None
        if self._exit_pending or exit_kind == "STOP":
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        elif exit_kind == "TAKE_PROFIT":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if signal is None or self._has_pending_orders():
            return
        if open_long and self.config.enable_long:
            if is_short:
                self._close_then_enter(OrderSide.BUY)
            elif not is_long:
                self._enter(OrderSide.BUY)
        elif open_short and self.config.enable_short:
            if is_long:
                self._close_then_enter(OrderSide.SELL)
            elif not is_short:
                self._enter(OrderSide.SELL)
        elif signal.bearish and not self.config.enable_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif signal.bullish and not self.config.enable_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side)

    def _close_then_enter(self, side: OrderSide) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = side
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _append_bar(self, bar: Bar) -> None:
        """Append one completed bar to the bounded signal history."""
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._closes.append(bar.close.as_double())

    def _current_signal(self) -> IchimokuSignal | None:
        """Return the signal for the latest completed bar."""
        return evaluate_ichimoku_signal(
            highs=list(self._highs),
            lows=list(self._lows),
            closes=list(self._closes),
            tenkan_period=self.config.tenkan_period,
            kijun_period=self.config.kijun_period,
            senkou_b_period=self.config.senkou_b_period,
            chikou_offset=self.config.chikou_offset,
            senkou_offset=self.config.senkou_offset,
            wait_for_cloud=self.config.wait_for_cloud,
        )

    def _protective_exit_kind(self, bar: Bar, *, is_long: bool) -> str | None:
        """Return STOP/TAKE_PROFIT from the actual average entry, rebuilt every bar."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return "STOP"
        if is_long:
            use_stop = self.config.use_long_stop_loss
            stop_pct = float(self.config.long_stop_loss_pct)
            use_take = self.config.use_long_take_profit
            take_pct = float(self.config.long_take_profit_pct)
        else:
            use_stop = self.config.use_short_stop_loss
            stop_pct = float(self.config.short_stop_loss_pct)
            use_take = self.config.use_short_take_profit
            take_pct = float(self.config.short_take_profit_pct)
        return protective_exit(
            is_long=is_long,
            average_entry=float(positions[0].avg_px_open),
            bar_high=bar.high.as_double(),
            bar_low=bar.low.as_double(),
            use_stop_loss=use_stop,
            stop_loss_pct=stop_pct,
            use_take_profit=use_take,
            take_profit_pct=take_pct,
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy has open or in-flight orders."""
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

    def _enter(self, side: OrderSide) -> None:
        """Submit one source-direction market entry through managed sizing."""
        assert self.instrument is not None
        price = self._closes[-1] if self._closes else 0.0
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(self.instrument.id, side, quantity))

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

    def _reset_history(self) -> None:
        """Recreate bounded history covering the longest displaced window."""
        history_size = self.config.senkou_b_period + self.config.senkou_offset - 1
        self._highs: deque[float] = deque(maxlen=history_size)
        self._lows: deque[float] = deque(maxlen=history_size)
        self._closes: deque[float] = deque(maxlen=history_size)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._in_long_state = False
        self._exit_pending = False
        self._deferred_entry = None
        self._reset_history()
