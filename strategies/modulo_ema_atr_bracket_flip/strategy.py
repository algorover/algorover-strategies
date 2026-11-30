from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "modulo-ema-atr-bracket-flip"


def modulo_even(close: float, divisor: float) -> bool:
    """Return whether Pine ``a % b == 0`` is true for the configured divisor."""
    if divisor <= 0.0:
        return False
    remainder = close % divisor
    return remainder < 1e-6 or abs(remainder - divisor) < 1e-6


def modulo_ema_signals(
    *,
    close: float,
    ema: float,
    divisor: float,
    use_modulo: bool,
) -> tuple[bool, bool]:
    """Return BUY/SELL booleans from the Pine entry conditions."""
    gate = modulo_even(close, divisor) if use_modulo else True
    buy = gate and close > ema
    sell = gate and close < ema
    return buy, sell


class ModuloEmaAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    divisor: PositiveFloat = 4.0
    use_modulo: bool = True
    ema_length: PositiveInt = 70
    atr_length: PositiveInt = 14
    atr_multiple: PositiveFloat = 4.0
    take_profit_rr: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ModuloEmaAtrBracketFlip(Strategy):
    """Modulo-filtered EMA direction flip with ATR bracket exits.

    FMZ index 4623 (指数修正分析过滤策略Modulo-Logic-With-EMA-Filter-Strategy.md).
    Executable Pine: ``BUY = evennumber and close > MA``,
    ``SELL = evennumber and close < MA`` with ``DPR=true`` direct flips; default
    ATR stop (``ohlc4 ± ATR*mult``) and 1R take-profit. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Swing and strategy-stop branches omitted.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the 0.3
    account-balance notional fraction). An opposite signal closes reduce-only first and
    opens only in ``on_position_closed`` once flat with nothing pending; brackets are set
    only for a submitted entry. The entry ATR is not recoverable after a restart, so a
    position without bracket state, or a net position without a strategy position record,
    is closed. Bracket exits latch until flat with nothing pending.
    """

    def __init__(self, config: ModuloEmaAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_multiple < 0.1:
            raise ValueError("atr_multiple must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._deferred_ohlc4 = 0.0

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
        ready = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not ready or self._has_pending():
            return
        close = bar.close.as_double()
        ohlc4 = (bar.open.as_double() + high + low + close) / 4.0
        buy, sell = self._signals(close)
        if buy and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close, ohlc4)
            else:
                self._open(OrderSide.BUY, close, ohlc4)
        elif sell and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close, ohlc4)
            else:
                self._open(OrderSide.SELL, close, ohlc4)

    def _signals(self, close: float) -> tuple[bool, bool]:
        return modulo_ema_signals(
            close=close,
            ema=self._ema.value,
            divisor=float(self.config.divisor),
            use_modulo=self.config.use_modulo,
        )

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart without the entry ATR: close rather than hold without a stop.
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _flip(self, side: OrderSide, close: float, ohlc4: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close)
        self._deferred_ohlc4 = ohlc4
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_bracket()
        if self._deferred_entry is None:
            return
        side, close = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, close, self._deferred_ohlc4)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ohlc4 = (bar.open.as_double() + high + low + close) / 4.0
        self._ema.update_raw(close)
        self._atr.update_raw(high, low, close)
        if not trade:
            return False
        return self._ema.initialized and self._atr.initialized

    def _open(self, side: OrderSide, close: float, ohlc4: float) -> None:
        if not self._enter(side, close):
            return
        atr_dist = self._atr.value * float(self.config.atr_multiple)
        if side == OrderSide.BUY:
            self._stop_price = ohlc4 - atr_dist
            risk = close - self._stop_price
            self._take_profit_price = close + risk * float(self.config.take_profit_rr)
        else:
            self._stop_price = ohlc4 + atr_dist
            risk = self._stop_price - close
            self._take_profit_price = close - risk * float(self.config.take_profit_rr)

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

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._ema.reset()
        self._atr.reset()
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
