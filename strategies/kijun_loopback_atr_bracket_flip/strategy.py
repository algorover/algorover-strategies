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
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "kijun-loopback-atr-bracket-flip"


class KijunLoopbackAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 14
    kijun_period: PositiveInt = 20
    atr_stop_mult: PositiveFloat = 1.5
    atr_take_profit_mult: PositiveFloat = 2.0
    equity_protect_pct: PositiveFloat = 30.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class KijunLoopbackAtrBracketFlip(Strategy):
    """Kijun-sen loopback entries with ATR bracket and equity protector (long/short).

    FMZ index 3715 (Kijun-Loopback-Strategy.md). Pine kijun = (highest(high,20)+lowest(low,20))/2.
    Long when ``open < kijun and close > kijun``; short when ``open > kijun and close < kijun``;
    flat-only entries. Exits: close below/above kijun plus ``strategy.exit`` ATR bracket.
    Forex point TP (100) and ``atr*100000`` stop sizing → ATR multiples (B-class). Equity
    protector closes all when floating loss exceeds 30% of the sizing budget. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``); entries remain flat-only. The ATR bracket is
    anchored at entry; after a restart it is rebuilt from the actual average entry and
    the current ATR, and a net position without a strategy position record is closed.
    The equity protector measures floating loss against ``initial_capital`` (no account
    balance reads). Bracket and protector exits latch: cancel open orders and keep closing
    reduce-only until flat with nothing pending, with no entry on that path.
    """

    def __init__(self, config: KijunLoopbackAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_stop_mult < 0.1:
            raise ValueError("atr_stop_mult must be at least 0.1")
        if not 0.1 <= config.equity_protect_pct <= 100:
            raise ValueError("equity_protect_pct must be between 0.1 and 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        period = int(config.kijun_period)
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self._take_profit_price = 0.0
        self._stop_price = 0.0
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
        kijun, base_long, base_short = state
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        is_flat = not is_long and not is_short

        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
            is_flat = True
        elif in_position:
            if not self._ensure_bracket(is_long=is_long):
                self._latch_exit(True)
                return
            if self._equity_stopout(close):
                self._latch_exit(True)
                return

        if is_long:
            if self._take_profit_price > 0.0 and high >= self._take_profit_price:
                self._latch_exit(True)
                return
            elif self._stop_price > 0.0 and low <= self._stop_price:
                self._latch_exit(True)
                return
            elif close < kijun:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_bracket()
                is_long = False
                is_flat = True

        if is_short:
            if self._take_profit_price > 0.0 and low <= self._take_profit_price:
                self._latch_exit(True)
                return
            elif self._stop_price > 0.0 and high >= self._stop_price:
                self._latch_exit(True)
                return
            elif close > kijun:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_bracket()
                is_short = False
                is_flat = True

        if self._has_pending():
            return

        if is_flat and base_long:
            self._enter(OrderSide.BUY, close)
        elif is_flat and base_short:
            self._enter(OrderSide.SELL, close)

    def _kijun(self) -> float | None:
        period = int(self.config.kijun_period)
        if len(self._highs) < period or len(self._lows) < period:
            return None
        highs = list(self._highs)[-period:]
        lows = list(self._lows)[-period:]
        return (max(highs) + min(lows)) / 2.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._atr.update_raw(high, low, close)
        kijun = self._kijun()
        if kijun is None or not self._atr.initialized:
            return None
        base_long = open_ < kijun and close > kijun
        base_short = open_ > kijun and close < kijun
        if not trade:
            return None
        return kijun, base_long, base_short

    def _set_bracket(self, side: OrderSide, entry: float, atr: float) -> None:
        stop_dist = atr * float(self.config.atr_stop_mult)
        tp_dist = atr * float(self.config.atr_take_profit_mult)
        if side == OrderSide.BUY:
            self._stop_price = entry - stop_dist
            self._take_profit_price = entry + tp_dist
        else:
            self._stop_price = entry + stop_dist
            self._take_profit_price = entry - tp_dist

    def _reset_bracket(self) -> None:
        self._take_profit_price = 0.0
        self._stop_price = 0.0

    def _ensure_bracket(self, *, is_long: bool) -> bool:
        """Rebuild a missing bracket from the actual average entry; False if impossible."""
        if self._stop_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not self._atr.initialized:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._set_bracket(OrderSide.BUY if is_long else OrderSide.SELL, entry, float(self._atr.value))
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._reset_bracket()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _equity_stopout(self, last: float) -> bool:
        """Floating loss beyond ``equity_protect_pct`` of the configured sizing budget."""
        assert self.instrument is not None
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        last_px = self.instrument.make_price(last)
        floating = sum(position.unrealized_pnl(last_px).as_double() for position in positions)
        if floating >= 0.0:
            return False
        budget = float(self.config.initial_capital)
        return abs(floating) / budget > float(self.config.equity_protect_pct) / 100.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None or not self._atr.initialized:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._set_bracket(side, price, float(self._atr.value))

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
        self._atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._reset_bracket()
        self._exit_pending = False
