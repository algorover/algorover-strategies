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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-sma-rsi-atr-swing-bracket"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaSmaRsiAtrSwingBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 20
    sma_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 1.5
    take_profit_atr_mult: PositiveFloat = 3.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaSmaRsiAtrSwingBracket(Strategy):
    """EMA/SMA crossover swing entries with RSI filter and ATR brackets.

    FMZ index 4810 (Dynamic-Long-Short-Swing-Trading-Strategy-with-Moving-Average-Crossover-Signal-System.md).
    Executable Pine: EMA(20) crosses above SMA(50) with RSI below 70 enters long; crossunder with RSI
    above 30 enters short. Brackets at entry use 1.5x and 3x ATR from entry price. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` replaces Pine risk-based qty.
    Review 2026-08-20: allow opposite crossover to flip before bracket exit (Pine
    ``strategy.entry`` reverses without waiting for ATR bracket).

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The ATR
    stop and target are recorded only when an entry is submitted; without a
    recorded bracket (e.g. after a restart) they are rebuilt from the actual
    average fill and the current ATR, and a position that cannot be protected
    is closed. A bracket hit cancels orders and latches reduce-only closes
    until actually flat with no working orders. A flip closes reduce-only first
    and opens only once flat with no working orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, bracket rebuild,
    exit latch and close-then-open flips.
    """

    def __init__(self, config: EmaSmaRsiAtrSwingBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_atr_mult < 0.1:
            raise ValueError("stop_atr_mult must be >= 0.1")
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float, float, float] | None = None
        if config.ema_length >= config.sma_length:
            raise ValueError("ema_length must be less than sma_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_ema: float | None = None
        self._prev_sma: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        # A flip that could not open before this bar is stale; the new bar decides.
        self._pending_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if (is_long or is_short) and not self._exit_pending:
            if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
                self._rebuild_brackets(long=is_long)
            # A position that still has no stop cannot be protected: close it.
            if self._stop_price <= 0.0 or self._bracket_hit(long=is_long, high=high, low=low):
                self._exit_pending = True

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending:
            self._run_exit_latch()
            return
        if self._has_pending() or not self._atr.initialized:
            return

        atr = float(self._atr.value)
        stop_mult = float(self.config.stop_atr_mult)
        target_mult = float(self.config.take_profit_atr_mult)
        if long_sig and self.config.allow_long and not is_long:
            entry = (OrderSide.BUY, close, close - atr * stop_mult, close + atr * target_mult)
            if is_short:
                self._reverse(entry)
                return
            self._enter(*entry)
        elif short_sig and self.config.allow_short and not is_short:
            entry = (OrderSide.SELL, close, close + atr * stop_mult, close - atr * target_mult)
            if is_long:
                self._reverse(entry)
                return
            self._enter(*entry)

    def _rebuild_brackets(self, *, long: bool) -> None:
        """Rebuild a missing ATR bracket from the actual average fill and current ATR."""
        positions = self._open_positions()
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0 or not self._atr.initialized:
            return
        atr = float(self._atr.value)
        stop_offset = atr * float(self.config.stop_atr_mult)
        target_offset = atr * float(self.config.take_profit_atr_mult)
        if long:
            self._stop_price = avg - stop_offset
            self._take_profit_price = avg + target_offset
        else:
            self._stop_price = avg + stop_offset
            self._take_profit_price = avg - target_offset

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_ema = self._prev_ema
        prev_sma = self._prev_sma
        self._ema.update_raw(close)
        self._sma.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.handle_bar(bar)

        long_sig = False
        short_sig = False
        if (
            trade
            and prev_ema is not None
            and prev_sma is not None
            and self._ema.initialized
            and self._sma.initialized
            and self._rsi.initialized
        ):
            ema = float(self._ema.value)
            sma = float(self._sma.value)
            rsi_pct = float(self._rsi.value) * 100.0
            long_sig = (
                _crossed_over(prev_ema, prev_sma, ema, sma)
                and rsi_pct < float(self.config.rsi_overbought)
            )
            short_sig = (
                _crossed_under(prev_ema, prev_sma, ema, sma)
                and rsi_pct > float(self.config.rsi_oversold)
            )

        if self._ema.initialized:
            self._prev_ema = float(self._ema.value)
        if self._sma.initialized:
            self._prev_sma = float(self._sma.value)
        return long_sig, short_sig

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop: float, target: float) -> bool:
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
        self._stop_price = stop
        self._take_profit_price = target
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
        self._pending_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False
            self._clear_brackets()

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        """Open a deferred reversal only once flat with no working orders."""
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_entry = None
        self._enter(*pending)

    def _reverse(self, entry: tuple[OrderSide, float, float, float]) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._clear_brackets()
        self._pending_entry = entry
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._sma.reset()
        self._rsi.reset()
        self._atr.reset()
        self._prev_ema = None
        self._prev_sma = None
        self._clear_brackets()
        self._exit_pending = False
        self._pending_entry = None
