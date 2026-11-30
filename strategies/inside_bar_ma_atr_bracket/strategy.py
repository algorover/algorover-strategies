from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "inside-bar-ma-atr-bracket"


class InsideBarMaAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    inside_bars: PositiveInt = 1
    ma_length: PositiveInt = 65
    use_ma_filter: bool = True
    atr_length: PositiveInt = 14
    atr_multiple: PositiveFloat = 5.0
    take_profit_rr: PositiveFloat = 2.0
    min_bars: PositiveInt = 40
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class InsideBarMaAtrBracket(Strategy):
    """Inside-bar pattern with SMA filter and ATR bracket exits (DPR flip).

    FMZ index 3009 (基于价格内部波动通道的看涨看跌策略Look-Up-and-Look-Down-Strategy-Based-on-Internal-Price-Channels.md).
    Executable Pine: bullish/bearish inside bar with optional SMA(65) filter; ``DPR=true`` same-bar
    flips; default ATR stop with RR take-profit. Source ``period: 3m`` → used TF
    ``3-MINUTE-LAST-EXTERNAL`` (pulled 120d). Managed ``order_fraction`` replaces percent-of-equity qty.

    Managed runtime contract (V3): openings are sized only by the shared
    capital-fraction decision with the Runtime exposure snapshot. The DPR flip
    closes reduce-only first and opens the new side (with the bracket computed on
    the signal bar) in ``on_position_closed`` once flat with no pending orders; a
    deferred flip is dropped at the next bar. The source ATR/RR bracket is kept
    as the loss exit; a stop or target hit cancels orders and latches reduce-only
    closes until actually flat with nothing pending, with no entry on that path.
    The stop anchors to the signal bar's OHLC4, so an open position without
    bracket state after a restart is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    flip, exit latch and restart protection.
    """

    def __init__(self, config: InsideBarMaAtrBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.inside_bars not in (1, 2, 3, 4):
            raise ValueError("inside_bars must be 1-4")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma = SimpleMovingAverage(int(config.ma_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._bar_index = 0
        self._highs: deque[float] = deque(maxlen=5)
        self._lows: deque[float] = deque(maxlen=5)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, tuple[float, float]] | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        buy, sell = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exit_hit = False
        if in_position:
            if self._stop_price <= 0.0:
                exit_hit = True  # no bracket state (restart): close rather than hold unprotected
            elif is_long:
                stop_hit = low <= self._stop_price
                tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
                exit_hit = stop_hit or tp_hit
            else:
                stop_hit = high >= self._stop_price
                tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
                exit_hit = stop_hit or tp_hit
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        close = bar.close.as_double()
        if buy:
            if is_long:
                return
            side = OrderSide.BUY
        elif sell:
            if is_short:
                return
            side = OrderSide.SELL
        else:
            return
        bracket = self._bracket(side, bar, close)
        if bracket is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, bracket)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close, bracket)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._stop_price = self._take_profit_price = 0.0
        if self._deferred_entry is None:
            return
        side, price, bracket = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, bracket)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._stop_price = self._take_profit_price = 0.0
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

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        self._bar_index += 1
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._ma.update_raw(close)
        self._atr.handle_bar(bar)

        buy = sell = False
        if (
            self._bar_index > int(self.config.min_bars)
            and len(self._highs) > int(self.config.inside_bars)
            and self._atr.initialized
        ):
            inside = self._inside_pattern()
            bull_bar = close > bar.open.as_double()
            bear_bar = close < bar.open.as_double()
            ma_ok = not self.config.use_ma_filter or (
                self._ma.initialized and close > float(self._ma.value)
            )
            ma_bear = not self.config.use_ma_filter or (
                self._ma.initialized and close < float(self._ma.value)
            )
            if inside and bull_bar and ma_ok:
                buy = True
            if inside and bear_bar and ma_bear:
                sell = True
        return buy, sell

    def _inside_pattern(self) -> bool:
        n = int(self.config.inside_bars)
        highs = list(self._highs)
        lows = list(self._lows)
        cur = len(highs) - 1
        if cur < n:
            return False
        for offset in range(1, n + 1):
            if highs[cur] >= highs[cur - offset] or lows[cur] <= lows[cur - offset]:
                return False
        return True

    def _bracket(self, side: OrderSide, bar: Bar, entry: float) -> tuple[float, float] | None:
        """Return the source (stop, take-profit) levels from the signal bar."""
        if not self._atr.initialized:
            return None
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        offset = float(self._atr.value) * float(self.config.atr_multiple)
        rr = float(self.config.take_profit_rr)
        if side == OrderSide.BUY:
            stop = ohlc4 - offset
            return stop, entry + (entry - stop) * rr
        stop = ohlc4 + offset
        return stop, entry - (stop - entry) * rr

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, bracket: tuple[float, float]) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._stop_price, self._take_profit_price = bracket
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ma.reset()
        self._atr.reset()
        self._bar_index = 0
        self._highs.clear()
        self._lows.clear()
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
