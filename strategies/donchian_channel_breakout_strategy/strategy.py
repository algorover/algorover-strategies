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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "donchian-channel-breakout-strategy"


class DonchianChannelBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    buy_period_enter: PositiveInt = 10
    buy_period_exit: PositiveInt = 10
    buy_exit_at_middle: bool = True
    take_profit_buy_pct: PositiveFloat = 2.5
    allow_long: bool = True
    sell_period_enter: PositiveInt = 20
    sell_period_exit: PositiveInt = 20
    sell_exit_at_middle: bool = True
    take_profit_sell_pct: PositiveFloat = 2.5
    allow_short: bool = True
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.24


class DonchianChannelBreakoutStrategy(Strategy):
    """Trade prior-bar Donchian stop levels with channel and profit exits.

    Pine recalculates each stop after a bar closes, so that value is active for
    the following bar. This implementation preserves that ordering by testing
    a completed bar against the previously stored levels before adding the bar
    to the channel windows. Orders are sent at the completed bar event because
    AlgoRover strategies consume bar data rather than intrabar ticks.

    Managed runtime contract: one netting position, entered only when flat
    with no working orders. Openings are sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (current equity, gross
    position, reserved opening orders). The source channel exits and profit
    targets are kept; an exit cancels open orders and closes reduce-only
    through a latch that repeats until the account is actually flat with no
    pending orders, and no entry is taken on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (position_percent
    of account balance replaced by order_fraction of initial_capital x leverage),
    exposure snapshot and exit latch.
    """

    def __init__(self, config: DonchianChannelBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        window = max(
            int(config.buy_period_enter),
            int(config.buy_period_exit),
            int(config.sell_period_enter),
            int(config.sell_period_exit),
        )
        self._highs: deque[float] = deque(maxlen=window)
        self._lows: deque[float] = deque(maxlen=window)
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
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        levels = self.channel_levels(
            list(self._highs),
            list(self._lows),
            buy_period_enter=int(self.config.buy_period_enter),
            buy_period_exit=int(self.config.buy_period_exit),
            buy_exit_at_middle=self.config.buy_exit_at_middle,
            sell_period_enter=int(self.config.sell_period_enter),
            sell_period_exit=int(self.config.sell_period_exit),
            sell_exit_at_middle=self.config.sell_exit_at_middle,
        )
        if self._exit_pending and self._latch_exit():
            # No entry while a risk exit is still working.
            self._append_bar(bar)
            return
        if levels is not None and not self._has_pending():
            self._process_bar(bar, levels)
        self._append_bar(bar)

    @staticmethod
    def channel_levels(
        highs: list[float],
        lows: list[float],
        *,
        buy_period_enter: int,
        buy_period_exit: int,
        buy_exit_at_middle: bool,
        sell_period_enter: int,
        sell_period_exit: int,
        sell_exit_at_middle: bool,
    ) -> tuple[float, float, float, float] | None:
        """Return long entry, long exit, short entry, and short exit levels."""
        required = max(
            buy_period_enter,
            buy_period_exit,
            sell_period_enter,
            sell_period_exit,
        )
        if len(highs) < required or len(lows) < required:
            return None

        def bounds(period: int) -> tuple[float, float]:
            return max(highs[-period:]), min(lows[-period:])

        buy_enter_high, _ = bounds(buy_period_enter)
        buy_exit_high, buy_exit_low = bounds(buy_period_exit)
        _, sell_enter_low = bounds(sell_period_enter)
        sell_exit_high, sell_exit_low = bounds(sell_period_exit)
        buy_exit = (
            (buy_exit_high + buy_exit_low) / 2.0
            if buy_exit_at_middle
            else buy_exit_low
        )
        sell_exit = (
            (sell_exit_high + sell_exit_low) / 2.0
            if sell_exit_at_middle
            else sell_exit_high
        )
        return buy_enter_high, buy_exit, sell_enter_low, sell_exit

    @staticmethod
    def bar_action(
        *,
        high: float,
        low: float,
        position: int,
        average_price: float | None,
        levels: tuple[float, float, float, float],
        take_profit_buy_pct: float,
        take_profit_sell_pct: float,
        allow_long: bool,
        allow_short: bool,
    ) -> int:
        """Return 1 to enter long, -1 to enter short, 2 to exit, or 0."""
        buy_enter, buy_exit, sell_enter, sell_exit = levels
        if position > 0:
            target = (
                average_price * (1.0 + take_profit_buy_pct / 100.0)
                if average_price is not None
                else None
            )
            return 2 if low <= buy_exit or (target is not None and high >= target) else 0
        if position < 0:
            target = (
                average_price * (1.0 - take_profit_sell_pct / 100.0)
                if average_price is not None
                else None
            )
            return 2 if high >= sell_exit or (target is not None and low <= target) else 0
        if allow_long and high >= buy_enter:
            return 1
        if allow_short and low <= sell_enter:
            return -1
        return 0

    def _process_bar(
        self,
        bar: Bar,
        levels: tuple[float, float, float, float],
    ) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        position = 1 if is_long else -1 if is_short else 0
        average_price = self._average_price() if position != 0 else None
        action = self.bar_action(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            position=position,
            average_price=average_price,
            levels=levels,
            take_profit_buy_pct=float(self.config.take_profit_buy_pct),
            take_profit_sell_pct=float(self.config.take_profit_sell_pct),
            allow_long=self.config.allow_long,
            allow_short=self.config.allow_short,
        )
        if action == 2:
            self._latch_exit()
        elif action != 0:
            self._enter(action, bar.close.as_double())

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

    def _append_bar(self, bar: Bar) -> None:
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())

    def _average_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return positions[0].avg_px_open

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, direction: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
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
        self._highs.clear()
        self._lows.clear()
