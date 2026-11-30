from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

_GMT4 = timezone(timedelta(hours=-4))


class _WilderRsi:
    """Pine ``ta.rsi``: Wilder average of gains/losses, 0-100 scale."""

    def __init__(self, length: int) -> None:
        self.length = int(length)
        self._prev: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev is None:
            self._prev = close
            return None
        change = close - self._prev
        self._prev = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.length:
                return None
            self._avg_gain = sum(self._gains) / self.length
            self._avg_loss = sum(self._losses) / self.length
            self._gains.clear()
            self._losses.clear()
        else:
            self._avg_gain = ((self.length - 1) * self._avg_gain + gain) / self.length
            self._avg_loss = ((self.length - 1) * (self._avg_loss or 0.0) + loss) / self.length
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = (self._avg_gain or 0.0) / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))
        return self.value

    def reset(self) -> None:
        self._prev = None
        self._gains.clear()
        self._losses.clear()
        self._avg_gain = None
        self._avg_loss = None
        self.value = None


STRATEGY_SLUG = "session-open-rsi-reversal-flip"


class SessionOpenRsiReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 2
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    session_hour_gmt4: int = 9
    hold_bars: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SessionOpenRsiReversalFlip(Strategy):
    """GMT-4 session-open direction with RSI reversal and short hold.

    FMZ index 4561 (开盘价势动量反转-RSI-交易策略-Market-Open-Momentum-Reversal-RSI-Trading-Strategy.md).
    Executable Pine: capture close at 09:30 GMT-4, set direction on the first bar
    after a 90s window, enter that side while RSI is not reversing, ``close_all``
    on RSI 70/30 reversal or after 10 minutes. Source ``period: 7m`` is not on
    the Binance kline list so this port uses ``1-HOUR-LAST-EXTERNAL``. C1 rescale:
    RSI 14 → 2; 90s/10min windows become next-bar direction then ``hold_bars=1``.
    Session start is the hourly bar whose GMT-4 open hour is 9.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a signal bar's high/low breaches the percentage from the actual
    average entry price (rebuilt from the cache after a restart), then latches (cancel open
    orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SessionOpenRsiReversalFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._open_price: float | None = None
        self._direction = 0.0
        self._direction_set = False
        self._hold_bars = 0
        self._session_date = None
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
        enter_long, enter_short, should_exit = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if should_exit and (is_long or is_short):
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = is_short = False

        if self._has_pending():
            return
        close = bar.close.as_double()
        if enter_long and not is_long:
            self._flip_or_enter(OrderSide.BUY, close, opposite_open=is_short)
        elif enter_short and not is_short:
            self._flip_or_enter(OrderSide.SELL, close, opposite_open=is_long)

    def _flip_or_enter(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _bar_open_gmt4(self, bar: Bar) -> datetime:
        close_dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        open_dt = close_dt - timedelta(hours=1)
        return open_dt.astimezone(_GMT4)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool]:
        close = bar.close.as_double()
        rsi = self._rsi.update(close)
        open_dt = self._bar_open_gmt4(bar)
        session_date = open_dt.date()
        is_session_start = open_dt.hour == int(self.config.session_hour_gmt4)
        if is_session_start and session_date != self._session_date:
            self._session_date = session_date
            self._open_price = close
            self._direction = 0.0
            self._direction_set = False
            self._hold_bars = 0
        elif (
            self._open_price is not None
            and not self._direction_set
            and session_date == self._session_date
        ):
            if close > self._open_price:
                self._direction = 1.0
            elif close < self._open_price:
                self._direction = -1.0
            else:
                self._direction = 0.0
            self._direction_set = True
            self._hold_bars = 0

        if self._direction_set:
            self._hold_bars += 1

        if rsi is None or not trade:
            return False, False, False

        reversal = (
            self._direction == 1.0 and rsi >= float(self.config.rsi_overbought)
        ) or (
            self._direction == -1.0 and rsi <= float(self.config.rsi_oversold)
        )
        within_hold = self._direction_set and self._hold_bars <= int(self.config.hold_bars)
        should_exit = reversal or (self._direction_set and not within_hold)
        can_enter = self._direction_set and self._direction != 0.0 and within_hold and not reversal
        enter_long = can_enter and self._direction == 1.0
        enter_short = can_enter and self._direction == -1.0
        return enter_long, enter_short, should_exit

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._open_price = None
        self._direction = 0.0
        self._direction_set = False
        self._hold_bars = 0
        self._session_date = None
        self._exit_pending = False
        self._deferred_entry = None
