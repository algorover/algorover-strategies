from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _camarilla_center_h4_l3(high: float, low: float, close: float) -> tuple[float, float, float]:
    spread = high - low
    center = close - spread * 0.618
    h4 = close + spread * 1.1 / 2.0
    l3 = close - spread * 1.1 / 4.0
    return center, h4, l3


class CamarillaEma200LowReversalLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    ema_length: PositiveInt = 200
    hi_lo_length: PositiveInt = 7
    camarilla_ema_length: PositiveInt = 9
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 3.5
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 250


class CamarillaEma200LowReversalLong(Strategy):
    """Camarilla center crossover above EMA200 lows for bottom reversal longs.

    FMZ index 4737 (最低点反转策略Bottom-Reversal-Strategy.md).
    Long when Camarilla center EMA(9) crosses above EMA of 200-bar lowest hlc3
    smoothed by EMA(7), with three prior closes below the lows band. Partial exits
    on close crossing under Camarilla H4 EMA(9) then S3 EMA(9). Pine trailing ATR
    stop is plot-only (no ``strategy.close``). Source ``period: 1m`` with 200-day
    semantics → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: CamarillaEma200LowReversalLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        ema_len = int(config.ema_length)
        self._hlc3_lows: deque[float] = deque(maxlen=ema_len)
        self._ema200_low: float | None = None
        self._prev_ema200_low: float | None = None
        self._ema_center_9: float | None = None
        self._prev_ema_center_9: float | None = None
        self._ema_h4_9: float | None = None
        self._prev_ema_h4_9: float | None = None
        self._ema_s3_9: float | None = None
        self._prev_ema_s3_9: float | None = None
        self._pending_daily_hlc: tuple[float, float, float] | None = None
        self._close_history: deque[float] = deque(maxlen=4)
        self._tp1_taken = False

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        entry_sig, tp1_sig, tp2_sig = signals
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        if is_long and not self._has_pending():
            if tp1_sig and not self._tp1_taken:
                self._close_fraction(0.5)
                self._tp1_taken = True
            elif tp2_sig:
                self.close_all_positions(trade_id, reduce_only=True)
                self._tp1_taken = False
        if entry_sig and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, bar.close.as_double())
            self._tp1_taken = False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0

        self._hlc3_lows.append(hlc3)
        if len(self._hlc3_lows) < self._hlc3_lows.maxlen:
            return None

        lowest = min(self._hlc3_lows)
        prev_ema200_low = self._ema200_low
        self._ema200_low = _ema_next(
            self._ema200_low,
            lowest,
            int(self.config.hi_lo_length),
        )
        if self._ema200_low is None:
            return None

        if self._pending_daily_hlc is not None:
            ph, pl, pc = self._pending_daily_hlc
            center, h4, l3 = _camarilla_center_h4_l3(ph, pl, pc)
            self._prev_ema_center_9 = self._ema_center_9
            self._prev_ema_h4_9 = self._ema_h4_9
            self._prev_ema_s3_9 = self._ema_s3_9
            self._ema_center_9 = _ema_next(
                self._ema_center_9,
                center,
                int(self.config.camarilla_ema_length),
            )
            self._ema_h4_9 = _ema_next(
                self._ema_h4_9,
                h4,
                int(self.config.camarilla_ema_length),
            )
            self._ema_s3_9 = _ema_next(
                self._ema_s3_9,
                l3,
                int(self.config.camarilla_ema_length),
            )

        if (
            self._ema_center_9 is None
            or self._ema_h4_9 is None
            or self._ema_s3_9 is None
            or self._prev_ema_center_9 is None
            or self._prev_ema_h4_9 is None
            or self._prev_ema_s3_9 is None
            or prev_ema200_low is None
        ):
            self._pending_daily_hlc = (high, low, close)
            self._close_history.append(close)
            self._prev_ema200_low = self._ema200_low
            return None

        entry_sig = False
        tp1_sig = False
        tp2_sig = False
        if trade:
            prior_below = False
            if len(self._close_history) >= 3:
                prior_below = (
                    self._close_history[-1] < self._ema200_low
                    or self._close_history[-2] < self._ema200_low
                    or self._close_history[-3] < self._ema200_low
                )
            entry_sig = (
                prior_below
                and _crossed_over(
                    self._prev_ema_center_9,
                    prev_ema200_low,
                    self._ema_center_9,
                    self._ema200_low,
                )
            )
            tp1_sig = _crossed_under(
                self._close_history[-1],
                self._prev_ema_h4_9,
                close,
                self._ema_h4_9,
            )
            tp2_sig = _crossed_under(
                self._close_history[-1],
                self._prev_ema_s3_9,
                close,
                self._ema_s3_9,
            )

        self._pending_daily_hlc = (high, low, close)
        self._close_history.append(close)
        self._prev_ema200_low = self._ema200_low
        if not trade:
            return False, False, False
        return entry_sig, tp1_sig, tp2_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _close_fraction(self, fraction: float) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        raw = position.quantity.as_double() * fraction
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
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
                strategy_slug="camarilla-ema200-low-reversal-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="camarilla-ema200-low-reversal-long", instrument_id=str(self.config.instrument_id),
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
        self._hlc3_lows.clear()
        self._ema200_low = None
        self._prev_ema200_low = None
        self._ema_center_9 = None
        self._prev_ema_center_9 = None
        self._ema_h4_9 = None
        self._prev_ema_h4_9 = None
        self._ema_s3_9 = None
        self._prev_ema_s3_9 = None
        self._pending_daily_hlc = None
        self._close_history.clear()
        self._tp1_taken = False

        return True
