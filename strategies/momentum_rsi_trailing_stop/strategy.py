from __future__ import annotations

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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-rsi-trailing-stop"
STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99


class MomentumRsiTrailingStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    momentum_length: PositiveInt = 12
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    trailing_activation_pct: float = 0.0
    trailing_stop_pct: float = 0.0
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MomentumRsiTrailingStop(Strategy):
    """Dual-momentum stop entries with RSI reversals and an optional trail.

    The source uses 30-minute bars. Positive first- and second-order momentum
    arms a buy stop above the bar high, while two negative values arm a sell
    stop below the bar low. Its RSI rules intentionally buy at overbought and
    sell at oversold levels. Zero trailing parameters disable the trail.

    Strategy Refactor V3: every opening (resting momentum stop entry or RSI market
    entry) is sized by the shared capital-fraction decision with the Runtime exposure
    snapshot (legacy notional_fraction 0.3 of balance maps to order_fraction 0.3 at
    leverage 1; no account-balance reads). Momentum stop entries are armed only while
    flat, and working entry orders are cancelled while a position is open. An RSI
    signal cancels working stop entries and enters at market only when nothing is
    pending; against an open position it closes reduce-only first and opens the new
    side only once ``on_position_closed`` proves the account flat. The trail and the
    added ``stop_loss_pct`` loss exit from the actual average fill cancel open orders
    and latch reduce-only closes until actually flat.
    """

    def __init__(self, config: MomentumRsiTrailingStopConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed max_total_exposure_fraction")
        if not STOP_LOSS_PCT_MIN <= float(config.stop_loss_pct) <= STOP_LOSS_PCT_MAX:
            raise ValueError("stop_loss_pct must be within [0.1, 99.99]")
        if float(config.rsi_oversold) >= float(config.rsi_overbought):
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if not 0.0 <= float(config.rsi_oversold) <= 100.0:
            raise ValueError("rsi_oversold must be in [0, 100]")
        if not 0.0 <= float(config.rsi_overbought) <= 100.0:
            raise ValueError("rsi_overbought must be in [0, 100]")
        if float(config.trailing_activation_pct) < 0.0:
            raise ValueError("trailing_activation_pct must be non-negative")
        if not 0.0 <= float(config.trailing_stop_pct) < 100.0:
            raise ValueError("trailing_stop_pct must be in [0, 100)")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._closes: list[float] = []
        self._trail_extreme: float | None = None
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
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        positive_momentum, negative_momentum = self._advance_indicators(close)
        if self._exit_pending and self._latch_exit():
            return
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if in_position:
            stop_hit = self._stop_hit(high, low, is_long=is_long)
            trail_hit = self._update_trail_and_check_exit(
                is_long=is_long,
                is_short=is_short,
                high=high,
                low=low,
            )
            if stop_hit or trail_hit:
                self._trail_extreme = None
                self._latch_exit()
                return
        else:
            self._trail_extreme = None

        rsi_side = self._rsi_entry_side(is_long=is_long, is_short=is_short)
        if rsi_side is not None:
            # The market entry replaces any working momentum stop entry.
            self.cancel_all_orders(instrument_id)
            if in_position:
                self._reverse(rsi_side, close)
            elif not self._has_pending():
                self._enter(rsi_side, close)
            self._trail_extreme = None
            return
        if in_position:
            # Momentum stop entries are armed only while flat.
            self.cancel_all_orders(instrument_id)
            return
        if positive_momentum:
            self._ensure_momentum_stop(OrderSide.BUY, high)
        elif negative_momentum:
            self._ensure_momentum_stop(OrderSide.SELL, low)
        else:
            self.cancel_all_orders(instrument_id)

    def _rsi_entry_side(self, *, is_long: bool, is_short: bool) -> OrderSide | None:
        """Return the source RSI market-entry side (compares the Nautilus RSI value)."""
        if not self._rsi.initialized:
            return None
        rsi_value = float(self._rsi.value)
        if rsi_value >= float(self.config.rsi_overbought) and not is_long:
            return OrderSide.BUY
        if rsi_value <= float(self.config.rsi_oversold) and not is_short:
            return OrderSide.SELL
        return None

    def _advance_indicators(self, close: float) -> tuple[bool, bool]:
        """Update state and return ``(positive_momentum, negative_momentum)``."""
        length = int(self.config.momentum_length)
        self._closes.append(close)
        maximum = length + 2
        if len(self._closes) > maximum:
            self._closes.pop(0)
        self._rsi.update_raw(close)
        if len(self._closes) < length + 2:
            return False, False
        mom0 = self._closes[-1] - self._closes[-1 - length]
        previous_mom0 = self._closes[-2] - self._closes[-2 - length]
        mom1 = mom0 - previous_mom0
        return mom0 > 0.0 and mom1 > 0.0, mom0 < 0.0 and mom1 < 0.0

    def _update_trail_and_check_exit(
        self,
        *,
        is_long: bool,
        is_short: bool,
        high: float,
        low: float,
    ) -> bool:
        """Advance the source trail and report whether the current bar exits."""
        trail_pct = float(self.config.trailing_stop_pct)
        if trail_pct == 0.0 or (not is_long and not is_short):
            self._trail_extreme = None
            return False

        activation_pct = float(self.config.trailing_activation_pct)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            return False

        if is_long:
            activated = activation_pct == 0.0 or high > entry * (1.0 + activation_pct / 100.0)
            if activated:
                self._trail_extreme = high if self._trail_extreme is None else max(
                    self._trail_extreme,
                    high,
                )
            return self._trail_extreme is not None and low < self._trail_extreme * (
                1.0 - trail_pct / 100.0
            )

        activated = activation_pct == 0.0 or low < entry * (1.0 - activation_pct / 100.0)
        if activated:
            self._trail_extreme = low if self._trail_extreme is None else min(
                self._trail_extreme,
                low,
            )
        return self._trail_extreme is not None and high > self._trail_extreme * (
            1.0 + trail_pct / 100.0
        )

    def _ensure_momentum_stop(self, side: OrderSide, bar_extreme: float) -> None:
        tick = self.instrument.price_increment.as_double()
        trigger = bar_extreme + tick if side == OrderSide.BUY else bar_extreme - tick
        trigger_price = self.instrument.make_price(trigger)
        open_orders = self.cache.orders_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if open_orders:
            current = open_orders[0]
            if current.side == side:
                self.modify_order(current, trigger_price=trigger_price)
            else:
                self.cancel_all_orders(self.config.instrument_id)
            return
        if self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ):
            return
        quantity = self._qty(bar_extreme)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                trigger_price=trigger_price,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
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
        """Percent loss exit from the actual average fill, checked on completed bars.

        A net position without a strategy position record (e.g. after a restart) has no
        recoverable entry, so it is treated as hit and closed rather than left unprotected.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; the new side waits until actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._closes.clear()
        self._trail_extreme = None
        self._exit_pending = False
        self._deferred_entry = None
