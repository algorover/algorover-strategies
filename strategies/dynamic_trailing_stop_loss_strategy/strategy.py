from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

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


TrailingAction = Literal["long", "short", "hold"]
STRATEGY_SLUG = "dynamic-trailing-stop-loss-strategy"


def _stop_hit(
    *, is_long: bool, avg_entry_price: float | None, low: float, high: float, stop_loss_pct: float,
) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so a bar exactly at the boundary is not missed by rounding.
    """
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


class DynamicTrailingStopLossStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    shift: float = 0.0
    allow_long: bool = True
    allow_short: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicTrailingStopLossStrategy(Strategy):
    """Trade reversals at a ratcheting high-low channel stop.

    The completed bar updates the stop order for the following bar. A long
    position ratchets a sell stop upward from the rolling low, while a short
    position ratchets a buy stop downward from the rolling high. When flat,
    the FMZ source uses the upper stop for both optional entry directions.
    Disabling an entry direction also disables reversals into that direction.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders. With
    a direction disabled the channel stop never closes the position, so a
    ``stop_loss_pct`` stop from the actual average fill, checked on completed bars,
    latches a reduce-only exit until flat with no pending orders.
    """

    def __init__(self, config: DynamicTrailingStopLossStrategyConfig) -> None:
        super().__init__(config)
        if float(config.shift) < 0.0:
            raise ValueError("shift must be non-negative")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.length)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._active_stop: float | None = None
        self._stop_position = 0
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._record_bar(data)
            self._refresh_stop(self._position_sign())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        position = self._position_sign()
        action = self.stop_action(
            position=position,
            active_stop=self._active_stop if self._stop_position == position else None,
            open_price=bar.open.as_double(),
            high_price=bar.high.as_double(),
            low_price=bar.low.as_double(),
            allow_long=self.config.allow_long,
            allow_short=self.config.allow_short,
        )
        self._record_bar(bar)
        # A reversal that could not open before this bar is stale; this bar decides.
        self._pending_entry = None
        instrument_id = self.config.instrument_id

        if self._exit_pending or self._stop_required(bar, position):
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            if position != 0:
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
            self._refresh_stop(position)
            return

        if action != "hold" and not self._has_pending():
            side = OrderSide.BUY if action == "long" else OrderSide.SELL
            if position != 0:
                # Close reduce-only first; the new side opens once actually flat.
                self._pending_entry = (side, bar.close.as_double())
                self.close_all_positions(instrument_id, reduce_only=True)
            else:
                self._enter(side, bar.close.as_double())
            position = 1 if action == "long" else -1

        self._refresh_stop(position)

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if not self.portfolio.is_flat(self.config.instrument_id) or self._has_pending():
            return
        self._pending_entry = None
        self._enter(*pending)

    def _stop_required(self, bar: Bar, position: int) -> bool:
        if position == 0:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(
            is_long=position > 0,
            avg_entry_price=avg,
            low=bar.low.as_double(),
            high=bar.high.as_double(),
            stop_loss_pct=float(self.config.stop_loss_pct),
        )

    @staticmethod
    def stop_action(
        *,
        position: int,
        active_stop: float | None,
        open_price: float,
        high_price: float,
        low_price: float,
        allow_long: bool,
        allow_short: bool,
    ) -> TrailingAction:
        """Return the final direction after evaluating the prior stop on one bar."""
        if active_stop is None:
            return "hold"
        if position > 0:
            return "short" if allow_short and low_price <= active_stop else "hold"
        if position < 0:
            return "long" if allow_long and high_price >= active_stop else "hold"

        long_hit = allow_long and high_price >= active_stop
        short_hit = allow_short and low_price <= active_stop
        if long_hit and short_hit:
            # Both flat-state entries share one stop; the later crossing sets the final side.
            return "long" if open_price < active_stop else "short"
        if long_hit:
            return "long"
        if short_hit:
            return "short"
        return "hold"

    @staticmethod
    def next_stop(
        *,
        highs: tuple[float, ...],
        lows: tuple[float, ...],
        shift: float,
        position: int,
        previous_stop: float | None,
        previous_position: int,
    ) -> float:
        """Return the stop computed at a bar close for activation on the next bar."""
        upper = max(highs) * (1.0 + shift / 100.0)
        lower = min(lows) * (1.0 - shift / 100.0)
        if position > 0:
            return max(lower, previous_stop) if previous_position > 0 and previous_stop else lower
        if position < 0:
            return min(upper, previous_stop) if previous_position < 0 and previous_stop else upper
        return upper

    def _record_bar(self, bar: Bar) -> None:
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())

    def _refresh_stop(self, position: int) -> None:
        if len(self._highs) < int(self.config.length):
            return
        self._active_stop = self.next_stop(
            highs=tuple(self._highs),
            lows=tuple(self._lows),
            shift=float(self.config.shift),
            position=position,
            previous_stop=self._active_stop,
            previous_position=self._stop_position,
        )
        self._stop_position = position

    def _position_sign(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._active_stop = None
        self._stop_position = 0
        self._exit_pending = False
        self._pending_entry = None
