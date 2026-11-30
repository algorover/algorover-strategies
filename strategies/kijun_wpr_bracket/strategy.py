from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "kijun-wpr-bracket"


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 1.0 / period
    return alpha * value + (1.0 - alpha) * prev


class KijunWprBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    kijun_period: PositiveInt = 20
    atr_period: PositiveInt = 2
    wpr_length: PositiveInt = 4
    wpr_long_threshold: float = -35.0
    wpr_short_threshold: float = -70.0
    atr_stop_mult: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class KijunWprBracket(Strategy):
    """Kijun baseline cross with Williams %R confirmation and ATR bracket.

    FMZ index 3226 (Daily-FX-Strategy-Based-on-Moving-Average-and-Williams-Indicator.md).
    Pine: long when open below and close above 20-bar midpoint (Kijun proxy) with
    WPR >= -35; short when open above and close below with WPR <= -70. Signal exit
    on close crossing back through baseline; ``strategy.exit`` bracket from ATR-based
    stop and fixed-point target mapped to ``take_profit_pct`` for crypto perps.
    One position at a time. Title says daily FX; backtest header ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Heikin Ashi input default false — regular OHLC.
    Managed capital-fraction sizing replaces FX lot sizing.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The ATR stop and
    percent target are anchored at the entry signal close; after a restart they are
    rebuilt from the actual average entry and the current ATR, and a net position
    without a strategy position record is closed. Bracket exits latch: cancel open
    orders and keep closing reduce-only until flat with nothing pending, with no entry
    on that path.
    """

    def __init__(self, config: KijunWprBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_stop_mult < 0.1:
            raise ValueError("atr_stop_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.kijun_period)
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self._wpr_highs: deque[float] = deque(maxlen=int(config.wpr_length))
        self._wpr_lows: deque[float] = deque(maxlen=int(config.wpr_length))
        self._prev_close: float | None = None
        self._atr_rma: float | None = None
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
        state = self._advance(bar, trade=True)
        if state is None:
            return

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        close = bar.close.as_double()

        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._atr_rma = rma_next(self._atr_rma, tr, int(self.config.atr_period))

        self._highs.append(high)
        self._lows.append(low)
        self._wpr_highs.append(high)
        self._wpr_lows.append(low)

        if len(self._highs) < self._highs.maxlen or self._atr_rma is None:
            self._prev_close = close
            return None

        kijun = (max(self._highs) + min(self._lows)) / 2.0
        hh = max(self._wpr_highs)
        ll = min(self._wpr_lows)
        wpr = -100.0 * (hh - close) / (hh - ll) if hh != ll else -50.0

        if not trade:
            self._prev_close = close
            return True

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                self._prev_close = close
                return True
            is_long = is_short = False
        elif in_position and not self._ensure_bracket(is_long=is_long):
            self._latch_exit(True)
            self._prev_close = close
            return True

        if self._has_pending():
            self._prev_close = close
            return True

        if is_long or is_short:
            stop_hit = (
                (is_long and self._stop_price > 0.0 and low <= self._stop_price)
                or (is_short and self._stop_price > 0.0 and high >= self._stop_price)
            )
            tp_hit = (
                (is_long and self._take_profit_price > 0.0 and high >= self._take_profit_price)
                or (is_short and self._take_profit_price > 0.0 and low <= self._take_profit_price)
            )
            sig_exit = (is_long and close < kijun) or (is_short and close > kijun)
            if stop_hit or tp_hit:
                self._latch_exit(True)
                self._prev_close = close
                return True
            if sig_exit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = self._take_profit_price = 0.0
                is_long = is_short = False

        if not is_long and not is_short:
            long_en = open_ < kijun and close > kijun and wpr >= float(self.config.wpr_long_threshold)
            short_en = open_ > kijun and close < kijun and wpr <= float(self.config.wpr_short_threshold)
            stop_dist = self._atr_rma * float(self.config.atr_stop_mult)
            tp_ratio = float(self.config.take_profit_pct) / 100.0
            if long_en and self._enter(OrderSide.BUY, close):
                self._stop_price = close - stop_dist
                self._take_profit_price = close * (1.0 + tp_ratio)
            elif short_en and self._enter(OrderSide.SELL, close):
                self._stop_price = close + stop_dist
                self._take_profit_price = close * (1.0 - tp_ratio)

        self._prev_close = close
        return True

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

    def _ensure_bracket(self, *, is_long: bool) -> bool:
        """Rebuild a missing bracket from the actual average entry; False if impossible."""
        if self._stop_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or self._atr_rma is None:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        stop_dist = self._atr_rma * float(self.config.atr_stop_mult)
        tp_ratio = float(self.config.take_profit_pct) / 100.0
        if is_long:
            self._stop_price = entry - stop_dist
            self._take_profit_price = entry * (1.0 + tp_ratio)
        else:
            self._stop_price = entry + stop_dist
            self._take_profit_price = entry * (1.0 - tp_ratio)
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._stop_price = self._take_profit_price = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        self._highs.clear()
        self._lows.clear()
        self._wpr_highs.clear()
        self._wpr_lows.clear()
        self._prev_close = None
        self._atr_rma = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
