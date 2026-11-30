from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-band-martingale-pyramid-long"


def ema_band_buy_signal(
    *,
    close: float,
    ema1: float,
    ema2: float,
    buy_level_pct: float,
) -> bool:
    """Return the Pine buy boolean with RSI/Stoch filters disabled."""
    discount = 1.0 - buy_level_pct / 100.0
    below_fast = close < ema1 * discount and ema1 < ema2
    below_slow = close < ema2 * discount and ema2 < ema1
    return below_fast or below_slow


def scaled_take_profit_price(avg_price: float, profit_pct: float, open_legs: int) -> float:
    """Mirror Pine ``position_avg_price * (1 + Profit/(100*opentrades))``."""
    if open_legs <= 0:
        return avg_price
    return avg_price * (1.0 + profit_pct / (100.0 * open_legs))


def martingale_add_limit(avg_price: float, open_legs: int, double_up_limit: float) -> float:
    """Return the next martingale limit price from the Pine source."""
    if open_legs == 1:
        return avg_price * (1.0 - double_up_limit / 100.0)
    return avg_price * (1.0 - double_up_limit / 50.0)


class EmaBandMartingalePyramidLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema1_period: PositiveInt = 55
    ema2_period: PositiveInt = 89
    max_open_orders: PositiveInt = 6
    buy_level_pct: PositiveFloat = 1.0
    profit_pct: PositiveFloat = 3.0
    double_up_limit: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.009375
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.06


class EmaBandMartingalePyramidLong(Strategy):
    """EMA band dip long with martingale pyramid adds and scaled take-profit.

    FMZ index 4622 (拓宽均线区间的马丁格尔止损炒股策略Martingale-Strategy-with-Expanded-Moving-Average-Range-for-Stock-Trading.md).
    Executable Pine (filters off): buy when close dips below the faster/slower EMA
    band while EMAs are ordered; add legs at ``avg*(1-DoubleUpLimit/100)`` then
    ``avg*(1-DoubleUpLimit/50)``; exit ``avg*(1+Profit/(100*opentrades))``. Limit
    semantics are approximated with bar high/low touch on the signal timeframe.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. RSI/Stoch filters default off.

    Sizing (Strategy Refactor V3): the initial entry and every add leg are one
    ``order_fraction`` of ``initial_capital x leverage`` through the shared managed
    decision with the Runtime exposure snapshot (current gross position plus
    reserved opening orders). The legacy port added equal legs (no doubling), so
    no multiplier is applied; at most ``max_open_orders`` legs are opened, one per
    bar, and ``order_fraction x max_open_orders <= max_total_exposure_fraction``
    is validated at construction. Take-profit and the added ``stop_loss_pct``
    loss exit (from the actual average fill, completed bars) close the actual
    position reduce-only; the stop latches (cancel orders, keep closing) until
    flat with nothing pending. After a restart with an open position the leg count
    is rebuilt from the position notional; the stop always derives from
    ``avg_px_open``.

    Changelog 2026-09-26: V3 managed sizing replaces balance x notional_fraction /
    2^(max_open_orders-1); bounded legs, stop_loss_pct loss exit, exit latch and
    restart leg rebuild.
    """

    def __init__(self, config: EmaBandMartingalePyramidLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.order_fraction * int(config.max_open_orders) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_open_orders exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema1 = ExponentialMovingAverage(int(config.ema1_period))
        self._ema2 = ExponentialMovingAverage(int(config.ema2_period))
        self._open_legs = 0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if not self._advance(bar, trade=True):
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        ema1 = self._ema1.value
        ema2 = self._ema2.value
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(low)):
            if self._latch_exit(is_long):
                return
            is_long = False
        if is_long and self._open_legs == 0 and not self._has_pending():
            # Restart with an open position: rebuild the leg count; the stop uses avg_px_open.
            self._open_legs = self._rebuild_legs()
        avg = self._average_entry_price()
        if is_long and avg is not None and self._open_legs > 0:
            tp = scaled_take_profit_price(avg, float(self.config.profit_pct), self._open_legs)
            if high >= tp:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_cycle()
                is_long = False
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        avg = self._average_entry_price()
        if is_long and avg is not None and self._open_legs > 0:
            if self._open_legs < int(self.config.max_open_orders):
                add_limit = martingale_add_limit(
                    avg,
                    self._open_legs,
                    float(self.config.double_up_limit),
                )
                if low <= add_limit and self._submit_entry(close):
                    self._open_legs += 1
            return
        if (
            not is_long
            and ema_band_buy_signal(
                close=close,
                ema1=ema1,
                ema2=ema2,
                buy_level_pct=float(self.config.buy_level_pct),
            )
        ):
            if self._submit_entry(close):
                self._open_legs = 1

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        self._ema1.update_raw(close)
        self._ema2.update_raw(close)
        if not trade:
            return False
        return self._ema1.initialized and self._ema2.initialized

    def _submit_entry(self, price: float) -> bool:
        """Size one leg through the managed decision; return True when submitted."""
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """One order_fraction leg; the Runtime snapshot counts filled and reserved legs."""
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

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net long without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._reset_cycle()
        return False

    def _rebuild_legs(self) -> int:
        """Estimate filled legs from position notional (every leg targets one fraction)."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return 0
        position = positions[0]
        c = self.config
        per_leg = c.initial_capital * c.leverage * c.order_fraction
        notional = (abs(float(position.quantity)) * float(position.avg_px_open)
                    * float(self.instrument.multiplier))
        return max(1, min(int(c.max_open_orders), round(notional / per_leg)))

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _reset_cycle(self) -> None:
        self._open_legs = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._reset_cycle()

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema1.reset()
        self._ema2.reset()
        self._reset_cycle()
        self._exit_pending = False
