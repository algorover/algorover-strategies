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
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "inside-bar-ema-breakout"


class PineEma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self.value is None:
            self.value = value
            return
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value


class InsideBarEmaBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    inside_lookback: PositiveInt = 2
    ema_length: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 0.04
    take_profit_pct: PositiveFloat = 0.105
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 15
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class InsideBarEmaBreakout(Strategy):
    """Inside-bar lookback breakout with EMA filter and percent bracket exits.

    FMZ index 3048 (基于内部柱线和移动平均线的自动量化交易策略Automated-Quantitative-Trading-Strategy-Based-on-Inside-Bar-and-Moving-Average.md).
    Pine: bullish/bearish inside bar within lookback; long when close>high[lookback] and close>EMA(50);
    short when close<low[lookback] and close<EMA. ADX filter default off (omitted). 4% stop and
    first TP at 10.5% approximate Pine multi-exit. Source backtest period 1h → 1-HOUR-LAST-EXTERNAL
    (catalog reused). Managed ``order_fraction`` sizing replaces equity-based contract sizing.

    Changelog: 2026-08-13 — percent stop loss now checks bar close (Pine ``slLongClose`` /
    ``slShortClose``) instead of intrabar high/low.

    Managed runtime contract (V3): openings are sized only by the shared
    capital-fraction decision with the Runtime exposure snapshot. An opposite
    signal closes reduce-only first and opens the new side in
    ``on_position_closed`` once flat with no pending orders (dropped at the next
    bar). The source percent bracket is kept as the loss exit; a stop or target
    hit cancels orders and latches reduce-only closes until actually flat with
    nothing pending, with no entry on that path. After a restart an open
    position with no bracket state gets it rebuilt from the average entry price.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, exit latch and restart bracket rebuild.
    """

    def __init__(self, config: InsideBarEmaBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction in [0.001, 1)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = PineEma(int(config.ema_length))
        self._highs: deque[float] = deque(maxlen=int(config.inside_lookback) + 3)
        self._lows: deque[float] = deque(maxlen=int(config.inside_lookback) + 3)
        self._opens: deque[float] = deque(maxlen=int(config.inside_lookback) + 3)
        self._closes: deque[float] = deque(maxlen=int(config.inside_lookback) + 3)
        self._inside_flags: deque[int] = deque(maxlen=int(config.inside_lookback) + 1)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        buy, sell = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        low = bar.low.as_double()
        high = bar.high.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exit_hit = False
        if in_position:
            if self._stop_price <= 0.0 and not self._rebuild_bracket(long=is_long):
                exit_hit = True  # no recoverable bracket: close rather than hold unprotected
            elif is_long:
                stop_hit = self._stop_price > 0.0 and close <= self._stop_price
                tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
                exit_hit = stop_hit or tp_hit
            else:
                stop_hit = self._stop_price > 0.0 and close >= self._stop_price
                tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
                exit_hit = stop_hit or tp_hit
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if buy and self.config.allow_long:
            if is_long:
                return
            side = OrderSide.BUY
        elif sell and self.config.allow_short:
            if is_short:
                return
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._stop_price = self._take_profit_price = 0.0
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _rebuild_bracket(self, *, long: bool) -> bool:
        """Rebuild the percent bracket from the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        if long:
            self._set_bracket_long(entry)
        else:
            self._set_bracket_short(entry)
        return True

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        close = bar.close.as_double()

        inside_flag = 0
        if len(self._highs) >= 1:
            prev_high = self._highs[-1]
            prev_low = self._lows[-1]
            if high < prev_high and low > prev_low:
                inside_flag = 1 if close >= open_ else -1

        self._highs.append(high)
        self._lows.append(low)
        self._opens.append(open_)
        self._closes.append(close)
        self._inside_flags.append(inside_flag)
        self._ema.update(close)

        buy = sell = False
        lookback = int(self.config.inside_lookback)
        if (
            trade
            and self._ema.initialized
            and len(self._highs) > lookback
            and len(self._inside_flags) > lookback
        ):
            ref_high = list(self._highs)[-(lookback + 1)]
            ref_low = list(self._lows)[-(lookback + 1)]
            recent = list(self._inside_flags)[-(lookback + 1) :]
            had_bull = any(flag == 1 for flag in recent)
            had_bear = any(flag == -1 for flag in recent)
            ema_val = float(self._ema.value)
            if had_bull and close > ref_high and close > ema_val:
                buy = True
            if had_bear and close < ref_low and close < ema_val:
                sell = True
        return buy, sell

    def _set_bracket_long(self, entry: float) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        self._stop_price = entry * (1.0 - sl)
        self._take_profit_price = entry * (1.0 + tp)

    def _set_bracket_short(self, entry: float) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        self._stop_price = entry * (1.0 + sl)
        self._take_profit_price = entry * (1.0 - tp)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        if side == OrderSide.BUY:
            self._set_bracket_long(price)
        else:
            self._set_bracket_short(price)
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
        self._ema.value = None
        self._highs.clear()
        self._lows.clear()
        self._opens.clear()
        self._closes.clear()
        self._inside_flags.clear()
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
