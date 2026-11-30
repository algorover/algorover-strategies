from __future__ import annotations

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


def n_bars_down_state(
    *,
    close: float,
    prev_close: float,
    prev_open: float,
    counter: int,
    n_length: int,
    pos_price: float,
) -> tuple[int, int, float]:
    """Pine NBD: count consecutive prior bars with close<=open; latch anchor when count>=n."""
    if prev_close <= prev_open:
        counter += 1
    elif prev_close > prev_open:
        counter = 0
    if counter >= n_length:
        pos_price = close
    pos = -1 if pos_price > 0.0 else 0
    return counter, pos, pos_price


STRATEGY_SLUG = "n-consecutive-bear-bar-short-bracket"


class NConsecutiveBearBarShortBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    n_length: PositiveInt = 4
    take_profit_pct: PositiveFloat = 0.0002
    stop_loss_pct: PositiveFloat = 0.0001
    entry_stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class NConsecutiveBearBarShortBracket(Strategy):
    """Short after N consecutive bearish bars with percent bracket exits.

    FMZ index 5504 (连续N根K线收阴策略N-Bar-Close-Below-Open-Short-Strategy.md).
    Pine counts ``close[1] <= open[1]`` streaks, latches ``posprice`` at signal close,
    and exits when ``low <= anchor - takeprofit`` or ``high >= anchor + stoploss``.
    Pine pip defaults 20/10 converted to price fractions for BTC-scale perps.
    Source ``period: 30m`` → ``30-MINUTE-LAST-EXTERNAL``.
    2026-08-21 review: bracket reset only clears anchor after entry (Pine order).

    Managed runtime (Strategy Refactor V3): one short position sized by
    ``capital_fraction_decision`` against the Runtime exposure snapshot. The source
    bracket anchor re-latches to the close while the streak continues, so an added
    ``entry_stop_loss_pct`` stop from the actual average fill cancels open orders
    and latches reduce-only closing until flat (no entry on that path).
    """

    def __init__(self, config: NConsecutiveBearBarShortBracketConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction exposure envelope must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.take_profit_pct < 1.0 or not 0.0 < config.stop_loss_pct < 1.0:
            raise ValueError("take_profit_pct and stop_loss_pct are fractions in (0, 1)")
        if not 0.1 <= config.entry_stop_loss_pct < 100:
            raise ValueError("entry_stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._counter = 0
        self._pos_price = 0.0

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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_open = self._prev_open
        prev_close = self._prev_close

        if prev_open is not None and prev_close is not None:
            self._counter, pos, self._pos_price = n_bars_down_state(
                close=close,
                prev_close=prev_close,
                prev_open=prev_open,
                counter=self._counter,
                n_length=int(self.config.n_length),
                pos_price=self._pos_price,
            )
        else:
            pos = 0

        if self._pos_price > 0.0:
            take_distance = self._pos_price * float(self.config.take_profit_pct)
            stop_distance = self._pos_price * float(self.config.stop_loss_pct)
            if low <= self._pos_price - take_distance or high >= self._pos_price + stop_distance:
                self._pos_price = 0.0

        self._prev_open = open_
        self._prev_close = close

        if not trade:
            return

        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (is_short and self._stop_hit(high)):
            self._latch_exit(not self.portfolio.is_flat(self.config.instrument_id))
            return
        if pos == 0:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if pos == -1 and not is_short and not self._has_pending():
            self._enter_short(close)

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_hit(self, price: float) -> bool:
        """Short percent stop from the actual average fill; a missing record fails closed."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return price * 100.0 >= entry * (100.0 + float(self.config.entry_stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_short(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.SELL,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self._exit_pending = False
        self._prev_open = None
        self._prev_close = None
        self._counter = 0
        self._pos_price = 0.0
