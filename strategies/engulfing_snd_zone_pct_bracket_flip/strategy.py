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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "engulfing-snd-zone-pct-bracket-flip"


class EngulfingSndZonePctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    zone_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 0.015
    take_profit_pct: PositiveFloat = 0.03
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EngulfingSndZonePctBracketFlip(Strategy):
    """Engulfing pattern with supply/demand zone break and percent brackets.

    FMZ index 4151 (Multi-Dimensional-Dynamic-ICT-Trading-Strategy-with-Engulfing-Patterns-and-Supply-Demand-Zone-Analysis-System.md).
    Pine long when bullish engulfing and ``close > demandZone`` (20-bar lowest low);
    short when bearish engulfing and ``close < supplyZone``; ``strategy.exit`` at 1.5% SL
    and 3% TP. Unused ``input.timeframe`` ignored; backtest header ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one netting position. Openings are sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal closes
    reduce-only first and opens the new side, arming its percent bracket, only once the
    strategy is flat with no working orders (dropped at the next bar). The existing
    percent stop/target fixed at entry is kept as the loss exit; a bracket hit cancels
    orders and latches reduce-only closes until actually flat. A position found without
    recorded bracket levels (e.g. after a restart) has them rebuilt from its average fill.
    """

    def __init__(self, config: EngulfingSndZonePctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be in (0, 1)")
        if not 0.0 < config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be in (0, 1)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=int(config.zone_length))
        self._lows: deque[float] = deque(maxlen=int(config.zone_length))
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float] | None = None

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if not self._exit_pending and (is_long or is_short) and self._stop_price <= 0.0:
            # Restart without recorded brackets: rebuild from the actual average fill.
            average = self._average_fill()
            if average is None:
                self._exit_pending = True
            else:
                self._set_brackets(average, long=is_long)
        if not self._exit_pending and (is_long or is_short):
            if self._bracket_hit(long=is_long, high=high, low=low):
                self._clear_brackets()
                self._exit_pending = True

        signals = self._advance(bar=bar, trade=True)
        if self._exit_pending:
            # No entry on the exit path, even once the latch releases.
            self._run_exit_latch(is_long or is_short)
            return
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        side: OrderSide | None = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if is_long or is_short:
            # Close the opposite side first; open only once actually flat.
            self._clear_brackets()
            self._pending_reversal = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, *, bar: Bar, trade: bool) -> tuple[bool, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < int(self.config.zone_length):
            self._stash(open_px, close)
            return None

        supply = max(self._highs)
        demand = min(self._lows)
        prev_open = self._prev_open
        prev_close = self._prev_close

        long_sig = False
        short_sig = False
        if trade and prev_open is not None and prev_close is not None:
            bullish = (
                prev_close < prev_open
                and close > open_px
                and close > prev_open
                and open_px < prev_close
            )
            bearish = (
                prev_close > prev_open
                and close < open_px
                and close < prev_open
                and open_px > prev_close
            )
            long_sig = bullish and close > demand
            short_sig = bearish and close < supply

        self._stash(open_px, close)
        return long_sig, short_sig

    def _stash(self, open_px: float, close: float) -> None:
        self._prev_open = open_px
        self._prev_close = close

    def _set_brackets(self, price: float, *, long: bool) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if long:
            self._stop_price = price * (1.0 - sl)
            self._take_profit_price = price * (1.0 + tp)
        else:
            self._stop_price = price * (1.0 + sl)
            self._take_profit_price = price * (1.0 - tp)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _run_exit_latch(self, in_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._set_brackets(price, long=side == OrderSide.BUY)

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._prev_open = None
        self._prev_close = None
        self._clear_brackets()
        self._exit_pending = False
        self._pending_reversal = None
