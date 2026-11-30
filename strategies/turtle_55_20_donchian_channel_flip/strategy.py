from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "turtle-55-20-donchian-channel-flip"


class Turtle5520DonchianChannelFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_length: PositiveInt = 55
    exit_length: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38
    warmup_days: PositiveInt = 90


class Turtle5520DonchianChannelFlip(Strategy):
    """Classic single-system turtle with 55-bar entry and 20-bar exit channels.

    FMZ index 5432 (趋势追踪-turtle系统Turtle-Trend-Trading-System.md).
    Executable Pine: long when ``close > highest(55)[1]``, short when
    ``close < lowest(55)[1]``; exit long on ``low < lowest(20)[1]``, exit short on
    ``high > highest(20)[1]``. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap. A channel exit without an entry signal latches reduce-only closes
    until flat; a channel exit with an entry signal closes first and opens once flat.
    """

    def __init__(self, config: Turtle5520DonchianChannelFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.exit_length >= config.entry_length:
            raise ValueError("exit_length must be less than entry_length")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_bar_type = config.bar_type
        cap = int(config.entry_length) + 1
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        price = bar.close.as_double()
        side = None
        if signals["enter_long"]:
            side = OrderSide.BUY
        elif signals["enter_short"]:
            side = OrderSide.SELL
        channel_exit = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        if channel_exit and side is None:
            # 20-bar channel stop: latch reduce-only closes until flat with nothing pending.
            self._latch_exit(True)
            return
        same_side = (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short)
        if side is None or (same_side and not channel_exit):
            return
        if is_long or is_short:
            # Close first (channel exit or flip); the entry opens only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_highs = list(self._highs)
        prev_lows = list(self._lows)
        self._highs.append(high)
        self._lows.append(low)

        entry_len = int(self.config.entry_length)
        exit_len = int(self.config.exit_length)
        if len(prev_highs) < entry_len or len(prev_lows) < entry_len:
            return None
        if not trade:
            return None

        entry_high = max(prev_highs[-entry_len:])
        entry_low = min(prev_lows[-entry_len:])
        exit_high = max(prev_highs[-exit_len:])
        exit_low = min(prev_lows[-exit_len:])
        return {
            "enter_long": close > entry_high,
            "enter_short": close < entry_low,
            "exit_long": low < exit_low,
            "exit_short": high > exit_high,
        }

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._highs.clear()
        self._lows.clear()
