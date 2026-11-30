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
from nautilus_trader.indicators import ExponentialMovingAverage, WeightedMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-wma-pip-trail-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaWmaPipTrailBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 30
    wma_period: PositiveInt = 60
    pip_ticks: PositiveInt = 20
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaWmaPipTrailBracketFlip(Strategy):
    """EMA/WMA cross flip with pip brackets and post-TP1 trailing stop.

    FMZ index 5056 (Dual-Moving-Average-Channel-Trading-Strategy.md). Enter long
    on ``crossover(ema, wma)`` and short on ``crossunder`` when flat. Brackets use
    Pine ``pip = input(20)*10*mintick`` converted to a runtime price fraction;
    after TP1 is touched SL2 ratchets per Pine ``TSL/TSS``. Source ``period: 3h``
    → ``1-HOUR-LAST-EXTERNAL`` (Binance no 3h); ``ema_period`` 30 and ``wma_period``
    60 remap Pine 10/20 by ×3.

    Changelog 2026-08-20: TSL/TSS ratchet uses previous bar open (Pine ``open[1]``),
    not the current bar open.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The
    entry-fixed pip stop (SL1, trailing SL2 after TP1) is the loss exit; an
    open position without recorded brackets (e.g. after restart) rebuilds
    them from the actual average fill. A stop or TP2 exit cancels orders and
    latches reduce-only closes until actually flat with no working orders (no
    entry on that bar).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart bracket
    rebuild and exit latch.
    """

    def __init__(self, config: EmaWmaPipTrailBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.ema_period >= config.wma_period:
            raise ValueError("ema_period must be less than wma_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._wma = WeightedMovingAverage(int(config.wma_period))
        self._prev_ema: float | None = None
        self._prev_wma: float | None = None
        self._entry_price = 0.0
        self._sl1 = 0.0
        self._sl2 = 0.0
        self._tp1 = 0.0
        self._tp2 = 0.0
        self._pip = 0.0
        self._tsl = 0.0
        self._tss = 0.0
        self._tp1_hit = False
        self._is_long = False
        self._prev_open: float | None = None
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if (is_long or is_short) and not self._exit_pending:
            if self._entry_price <= 0.0:
                self._rebuild_brackets(short=is_short)
            if not self._exit_pending:
                self._refresh_trailing(open_, high, low, is_long=is_long)
                if self._should_close(open_, is_long=is_long):
                    self._exit_pending = True
                    self._clear_trade()

        long_sig, short_sig = self._advance(close, trade=True)
        if self._exit_pending:
            self._run_exit_latch()
            self._prev_open = open_
            return
        if (
            long_sig is not None
            and not self._has_pending()
            and (long_sig or short_sig)
            and not is_long
            and not is_short
        ):
            pip = self._pip_distance()
            if long_sig:
                if self._enter(OrderSide.BUY, close):
                    self._setup_brackets(entry=close, pip=pip, short=False)
            elif short_sig:
                if self._enter(OrderSide.SELL, close):
                    self._setup_brackets(entry=close, pip=pip, short=True)

        self._prev_open = open_

    def _pip_distance(self) -> float:
        tick = float(self.instrument.price_increment)
        return float(self.config.pip_ticks) * 10.0 * tick

    def _rebuild_brackets(self, *, short: bool) -> None:
        """Rebuild lost bracket state from the actual average fill, else latch an exit."""
        positions = self._open_positions()
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            self._exit_pending = True
            return
        self._setup_brackets(entry=avg, pip=self._pip_distance(), short=short)

    def _setup_brackets(self, *, entry: float, pip: float, short: bool) -> None:
        self._entry_price = entry
        self._pip = pip
        sign = -1.0 if short else 1.0
        self._sl1 = entry - pip * sign
        self._sl2 = self._sl1
        self._tp1 = entry + pip * sign
        self._tp2 = entry + pip * 2.0 * sign
        self._tsl = 0.0
        self._tss = 0.0
        self._tp1_hit = False
        self._is_long = not short
        self._prev_open = None

    def _refresh_trailing(self, open_: float, high: float, low: float, *, is_long: bool) -> None:
        pip = self._pip
        prev_open = self._prev_open
        if is_long:
            tvl = max(self._tp1, open_) - pip
            if prev_open is not None and prev_open > self._tsl:
                self._tsl = max(tvl, self._tsl)
            else:
                self._tsl = tvl
            if high > self._tp1 and open_ <= self._tp1:
                self._sl2 = min(self._entry_price, self._tsl)
                self._tp1_hit = True
            if not self._tp1_hit and (low <= self._sl1 or high >= self._tp1):
                self._tp1_hit = high >= self._tp1
        else:
            tvs = min(self._tp1, open_) + pip
            if prev_open is not None and self._tss > 0.0 and prev_open < self._tss:
                self._tss = min(tvs, self._tss)
            else:
                self._tss = tvs
            if low < self._tp1 and open_ >= self._tp1:
                self._sl2 = max(self._entry_price, self._tss)
                self._tp1_hit = True
            if not self._tp1_hit and (high >= self._sl1 or low <= self._tp1):
                self._tp1_hit = low <= self._tp1

    def _should_close(self, open_: float, *, is_long: bool) -> bool:
        if is_long:
            stop = self._sl2 if self._tp1_hit else self._sl1
            if open_ < stop:
                return True
            return open_ >= self._tp2
        stop = self._sl2 if self._tp1_hit else self._sl1
        if open_ > stop:
            return True
        return open_ <= self._tp2

    def _advance(self, close: float, *, trade: bool) -> tuple[float | None, float | None]:
        prev_ema = self._prev_ema
        prev_wma = self._prev_wma
        self._ema.update_raw(close)
        self._wma.update_raw(close)
        if not self._ema.initialized or not self._wma.initialized:
            return None, None
        ema = float(self._ema.value)
        wma = float(self._wma.value)
        long_sig = short_sig = False
        if trade and prev_ema is not None and prev_wma is not None:
            long_sig = _crossed_over(prev_ema, prev_wma, ema, wma)
            short_sig = _crossed_under(prev_ema, prev_wma, ema, wma)
        self._prev_ema = ema
        self._prev_wma = wma
        if not trade:
            return None, None
        return long_sig, short_sig

    def _clear_trade(self) -> None:
        self._entry_price = 0.0
        self._sl1 = 0.0
        self._sl2 = 0.0
        self._tp1 = 0.0
        self._tp2 = 0.0
        self._pip = 0.0
        self._tsl = 0.0
        self._tss = 0.0
        self._tp1_hit = False
        self._prev_open = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False
            self._clear_trade()

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._wma.reset()
        self._prev_ema = None
        self._prev_wma = None
        self._prev_open = None
        self._clear_trade()
        self._exit_pending = False
