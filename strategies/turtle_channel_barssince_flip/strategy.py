from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _next_barssince(previous: int | None, condition: bool) -> int | None:
    if condition:
        return 0
    if previous is None:
        return None
    return previous + 1


def _shifted_barssince(prev_condition: bool, since: int | None) -> int | None:
    """Pine ``barssince(series[1])`` at the current bar."""
    if prev_condition:
        return 0
    return since


STRATEGY_SLUG = "turtle-channel-barssince-flip"


class TurtleChannelBarssinceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_length: PositiveInt = 20
    exit_length: PositiveInt = 10
    warmup_days: PositiveInt = 70
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TurtleChannelBarssinceFlip(Strategy):
    """Donchian channel entries with shorter exit channels and barssince gating.

    FMZ index 5273 (Adaptive-Channel-Breakout-Strategy.md). Pine breaks 20-bar
    highs/lows for entries and 10-bar extremes for exits, alternating via
    ``barssince`` against the prior opposite signal. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-20: crossover + Pine ``barssince(cond) < barssince(opp[1])`` gates.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the earlier
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches until flat
    with nothing pending.
    """

    def __init__(self, config: TurtleChannelBarssinceFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        max_len = max(int(config.entry_length), int(config.exit_length))
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=max_len + 1)
        self._lows: deque[float] = deque(maxlen=max_len + 1)
        self._since_buy: int | None = None
        self._since_sell: int | None = None
        self._since_buy_exit: int | None = None
        self._since_sell_exit: int | None = None
        self._prev_buy = False
        self._prev_sell = False
        self._prev_buy_exit = False
        self._prev_sell_exit = False
        self._long_open = False
        self._short_open = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        sig = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._long_open = self._short_open = False
            if self._latch_exit(in_position):
                return
        if sig is None:
            return

        close = bar.close.as_double()
        if self._long_open and sig["buy_exit"]:
            self.close_all_positions(trade_id, reduce_only=True)
            self._long_open = False
        if self._short_open and sig["sell_exit"]:
            self.close_all_positions(trade_id, reduce_only=True)
            self._short_open = False

        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if sig["buy"] and not is_long:
            self._long_open = True
            self._short_open = False
            if is_short:
                # Close reduce-only first; the long opens only once actually flat.
                self._deferred_entry = (OrderSide.BUY, close)
                self.close_all_positions(trade_id, reduce_only=True)
                return
            self._enter(OrderSide.BUY, close)
        elif sig["sell"] and not is_short:
            self._short_open = True
            self._long_open = False
            if is_long:
                self._deferred_entry = (OrderSide.SELL, close)
                self.close_all_positions(trade_id, reduce_only=True)
                return
            self._enter(OrderSide.SELL, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        return self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_highs = list(self._highs)
        prev_lows = list(self._lows)
        prev_high = prev_highs[-1] if prev_highs else high
        prev_low = prev_lows[-1] if prev_lows else low

        entry_len = int(self.config.entry_length)
        exit_len = int(self.config.exit_length)
        if len(prev_highs) < entry_len or len(prev_lows) < entry_len:
            self._highs.append(high)
            self._lows.append(low)
            return None
        if len(prev_highs) < exit_len or len(prev_lows) < exit_len:
            self._highs.append(high)
            self._lows.append(low)
            return None

        upper = max(prev_highs[-entry_len:])
        lower = min(prev_lows[-entry_len:])
        sup = max(prev_highs[-exit_len:])
        sdown = min(prev_lows[-exit_len:])

        buy_signal = high == upper or (prev_high <= upper and high > upper)
        sell_signal = low == lower or (prev_low >= lower and low < lower)
        buy_exit = low == sdown or (prev_low >= sdown and low < sdown)
        sell_exit = high == sup or (prev_high <= sup and high > sup)

        shifted_since_sell = _shifted_barssince(self._prev_sell, self._since_sell)
        shifted_since_buy = _shifted_barssince(self._prev_buy, self._since_buy)
        shifted_since_sell_exit = _shifted_barssince(self._prev_sell_exit, self._since_sell_exit)
        shifted_since_buy_exit = _shifted_barssince(self._prev_buy_exit, self._since_buy_exit)

        buy = (
            buy_signal
            and shifted_since_sell is not None
            and 0 < shifted_since_sell
        )
        sell = (
            sell_signal
            and shifted_since_buy is not None
            and 0 < shifted_since_buy
        )
        exit_buy = (
            buy_exit
            and shifted_since_sell_exit is not None
            and 0 < shifted_since_sell_exit
        )
        exit_sell = (
            sell_exit
            and shifted_since_buy_exit is not None
            and 0 < shifted_since_buy_exit
        )

        self._since_buy = _next_barssince(self._since_buy, buy_signal)
        self._since_sell = _next_barssince(self._since_sell, sell_signal)
        self._since_buy_exit = _next_barssince(self._since_buy_exit, buy_exit)
        self._since_sell_exit = _next_barssince(self._since_sell_exit, sell_exit)
        self._prev_buy = buy_signal
        self._prev_sell = sell_signal
        self._prev_buy_exit = buy_exit
        self._prev_sell_exit = sell_exit

        self._highs.append(high)
        self._lows.append(low)

        if not trade:
            return None
        return {"buy": buy, "sell": sell, "buy_exit": exit_buy, "sell_exit": exit_sell}

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self._highs.clear()
        self._lows.clear()
        self._since_buy = None
        self._since_sell = None
        self._since_buy_exit = None
        self._since_sell_exit = None
        self._prev_buy = False
        self._prev_sell = False
        self._prev_buy_exit = False
        self._prev_sell_exit = False
        self._long_open = False
        self._short_open = False
        self._exit_pending = False
        self._deferred_entry = None
