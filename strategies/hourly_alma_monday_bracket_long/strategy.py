from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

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


STRATEGY_SLUG = "hourly-alma-monday-bracket-long"


def _pine_dayofweek(dt: datetime) -> int:
    return (dt.isoweekday() % 7) + 1


class ArnaudLegouxMovingAverage:
    def __init__(self, period: int, offset: float, sigma: float) -> None:
        self.period = period
        self.value: float | None = None
        self._prices: deque[float] = deque(maxlen=period)
        center = offset * (period - 1)
        width = period / sigma
        self._weights = [
            pow(2.718281828459045, -((index - center) ** 2) / (2.0 * width * width))
            for index in range(period)
        ]
        self._weight_sum = sum(self._weights)

    def update(self, close: float) -> float | None:
        self._prices.append(close)
        if len(self._prices) < self.period:
            return None
        self.value = sum(price * weight for price, weight in zip(self._prices, self._weights)) / self._weight_sum
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prices.clear()


class HourlyAlmaMondayBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 17
    alma_offset: PositiveFloat = 0.85
    alma_sigma: PositiveFloat = 6.0
    long_stop_loss_pct: PositiveFloat = 0.10
    long_take_profit_pct: PositiveFloat = 0.30
    allow_long: bool = True
    allow_short: bool = False
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HourlyAlmaMondayBracketLong(Strategy):
    """Monday ALMA cross-up long with percent bracket and Sunday flat.

    FMZ index 4076 (Multi-Timeframe-Moving-Average-Combined-with-Trading-Hours-Quantitative-Trading-Strategy.md).
    Executable Pine default ALMA(17): long when Monday and ``close>ma`` with prior close below; ``strategy.exit``
    TP/SL from avg price; ``strategy.close`` on Sunday. ``shortEntry`` default false — long only.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. Bracket levels are
    recorded only for a submitted entry, follow the actual ``avg_px_open`` and are
    rebuilt from it after a restart (instead of an empty bracket closing at once); a net
    position without a strategy long position record is closed. Bracket exits latch
    (cancel open orders, keep closing reduce-only) until flat with nothing pending.
    """

    def __init__(self, config: HourlyAlmaMondayBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("long_stop_loss_pct", "long_take_profit_pct"):
            if not 0.001 <= getattr(config, name) < 1.0:
                raise ValueError(f"{name} must be a fraction of at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._alma = ArnaudLegouxMovingAverage(
            int(config.ma_length),
            float(config.alma_offset),
            float(config.alma_sigma),
        )
        self._prev_close: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar, trade=True)
        if state is None:
            return

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()

        if in_position and not self._exit_pending and is_long and state["sunday_close"]:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        exit_hit = (
            in_position
            and not self._exit_pending
            and self._risk_exit_hit(high, low, is_long=is_long)
        )
        if self._exit_pending or exit_hit:
            self._stop_price = 0.0
            self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = False

        if self._has_pending():
            return

        if (
            self.config.allow_long
            and state["long_entry"]
            and not is_long
        ):
            if self._enter(close):
                self._stop_price = close * (1.0 - float(self.config.long_stop_loss_pct))
                self._take_profit_price = close * (1.0 + float(self.config.long_take_profit_pct))

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        entry = self._entry_price()
        if not is_long or entry is None or entry <= 0.0:
            # Short or unrecorded net position on a long-only strategy: exit.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart without recorded bracket state: rebuild from the actual average entry.
            self._set_bracket(entry)
        if low <= self._stop_price or high >= self._take_profit_price:
            return True
        self._set_bracket(entry)
        return False

    def _set_bracket(self, entry: float) -> None:
        self._stop_price = entry * (1.0 - float(self.config.long_stop_loss_pct))
        self._take_profit_price = entry * (1.0 + float(self.config.long_take_profit_pct))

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
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        ma = self._alma.update(close)
        if ma is None or self._prev_close is None:
            self._prev_close = close
            return None

        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        pine_day = _pine_dayofweek(dt)
        monday = pine_day == 2
        sunday = pine_day == 1
        long_entry = (
            close > ma
            and self._prev_close < ma
            and monday
        )
        self._prev_close = close
        return {"long_entry": long_entry, "sunday_close": sunday}

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._alma.reset()
        self._prev_close = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
