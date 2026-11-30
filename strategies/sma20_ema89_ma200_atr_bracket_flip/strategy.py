from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "sma20-ema89-ma200-atr-bracket-flip"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if config.stop_loss_atr_mult < 0.1:
        raise ValueError("stop_loss_atr_mult must be at least 0.1")


class Sma20Ema89Ma200AtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_short_length: PositiveInt = 20
    ema_medium_length: PositiveInt = 89
    sma_long_length: PositiveInt = 200
    atr_length: PositiveInt = 14
    stop_loss_atr_mult: PositiveFloat = 2.0
    take_profit_atr_mult: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 250


class Sma20Ema89Ma200AtrBracketFlip(Strategy):
    """SMA20/EMA89 cross with SMA200 filter and locked ATR brackets.

    FMZ index 5430 (趋势过滤多均线交叉ATR风控量化策略-Multi-Moving-Average-Crossover-Strategy-with-Trend-Filter-and-ATR-Risk-Management.md).
    Executable Pine: long when ``close > ma200`` and ``crossover(ma20, ema89)`` while
    flat; short symmetric below MA200; bracket stop/limit from entry ATR (2× / 3×).
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Opening orders (only while flat) go through the shared managed capital-fraction
    decision with the Runtime exposure snapshot. A bracket touch cancels open orders and
    closes reduce-only through a persistent latch until flat with nothing pending. A
    position without bracket state (restart: the entry ATR is not recoverable) is closed
    through the same latch instead of being held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and restart
    protection.
    """

    def __init__(self, config: Sma20Ema89Ma200AtrBracketFlipConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma20 = SimpleMovingAverage(int(config.sma_short_length))
        self._ema89 = ExponentialMovingAverage(int(config.ema_medium_length))
        self._ma200 = SimpleMovingAverage(int(config.sma_long_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_ma20: float | None = None
        self._prev_ema89: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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

        high = bar.high.as_double()
        low = bar.low.as_double()
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        # A position without entry bracket state (restart; the entry ATR is unknown) is
        # closed through the latch rather than held unprotected.
        bracket_exit = in_position and (
            self._stop_price <= 0.0 or self._bracket_hit(long=is_long, high=high, low=low)
        )
        if bracket_exit:
            self._clear_brackets()
        if self._exit_pending or bracket_exit:
            if self._latch_exit(in_position):
                return
            in_position = False

        if signals is None or self._has_pending() or in_position:
            return

        close = bar.close.as_double()
        atr = signals["atr"]
        if signals["long"]:
            self._enter(OrderSide.BUY, close)
            self._set_brackets(long=True, entry=close, atr=atr)
        elif signals["short"]:
            self._enter(OrderSide.SELL, close)
            self._set_brackets(long=False, entry=close, atr=atr)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on that path.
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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        prev_ma20 = self._prev_ma20
        prev_ema89 = self._prev_ema89
        self._ma20.update_raw(close)
        self._ema89.update_raw(close)
        self._ma200.update_raw(close)
        self._atr.handle_bar(bar)

        if not all(
            x.initialized for x in (self._ma20, self._ema89, self._ma200, self._atr)
        ):
            return None

        ma20 = float(self._ma20.value)
        ema89 = float(self._ema89.value)
        ma200 = float(self._ma200.value)
        atr = float(self._atr.value)
        self._prev_ma20 = ma20
        self._prev_ema89 = ema89

        if not trade or prev_ma20 is None or prev_ema89 is None:
            return None

        cross_up = _crossed_over(prev_ma20, prev_ema89, ma20, ema89)
        cross_dn = _crossed_under(prev_ma20, prev_ema89, ma20, ema89)
        return {
            "long": close > ma200 and cross_up,
            "short": close < ma200 and cross_dn,
            "atr": atr,
        }

    def _set_brackets(self, *, long: bool, entry: float, atr: float) -> None:
        sl = float(self.config.stop_loss_atr_mult) * atr
        tp = float(self.config.take_profit_atr_mult) * atr
        if long:
            self._stop_price = entry - sl
            self._take_profit_price = entry + tp
        else:
            self._stop_price = entry + sl
            self._take_profit_price = entry - tp

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        # Each level is checked on its own so a non-positive target never disables the stop.
        stop, take = self._stop_price, self._take_profit_price
        if long:
            return (stop > 0.0 and low <= stop) or (take > 0.0 and high >= take)
        return (stop > 0.0 and high >= stop) or (take > 0.0 and low <= take)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._ma20.reset()
        self._ema89.reset()
        self._ma200.reset()
        self._atr.reset()
        self._prev_ma20 = None
        self._prev_ema89 = None
        self._clear_brackets()
