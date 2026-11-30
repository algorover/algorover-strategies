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


STRATEGY_SLUG = "fvg-bos-multitf-breakout"


class FvgBosMultitfBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    fvg_length: PositiveInt = 3
    risk_reward: PositiveFloat = 2.0
    stop_loss_factor: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FvgBosMultitfBreakout(Strategy):
    """Daily FVG with 1-hour BOS breakout and bar-range brackets.

    FMZ index 3113 — 基于历史回测的多时间周期公平价值缺口突破策略-Multi-timeframe-Fair-Value-Gap-Breakout-Strategy-with-Historical-Backtest.md.
    1-hour BOS via subscribed HTF bars; daily FVG and entries on signal bars.
    Pine ``strategy.entry`` stop/limit approximated as market entry plus bar-range
    stop and risk-reward take-profit. Bar TF: source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The existing entry-bar bracket (``low``/``high`` x
    ``stop_loss_factor`` stop, risk-reward target) is the loss exit; a hit, or an open
    position without recorded bracket state for its side (e.g. after a restart), cancels
    open orders and latches reduce-only closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart protection.
    """

    def __init__(self, config: FvgBosMultitfBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.stop_loss_factor <= 1.0:
            raise ValueError("stop_loss_factor must be between 0.01 and 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type, self.htf_composite_bar_type = self._resolve_htf_bar_type()
        length = int(config.fvg_length)
        self._htf_highs: deque[float] = deque(maxlen=length + 2)
        self._htf_lows: deque[float] = deque(maxlen=length + 2)
        self._daily_bars: deque[tuple[float, float, float, float]] = deque(maxlen=3)
        self._bos_high = 0.0
        self._bos_low = 0.0
        self._bos_up = False
        self._bos_down = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side: OrderSide | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

    def _resolve_htf_bar_type(self) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{self.config.htf_bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None
        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        aggregated: list[BarType] = []
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        if self.htf_composite_bar_type is None:
            self.request_bars(self.htf_bar_type, start=start)
            self.subscribe_bars(self.htf_bar_type)
        else:
            aggregated.append(self.htf_composite_bar_type)
            self.subscribe_bars(self.htf_composite_bar_type)
            self.request_aggregated_bars(aggregated, start=start)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if self._is_htf_bar(data):
            self._on_htf_bar(data)
        elif data.bar_type == self.signal_bar_type:
            self._on_signal_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if self._is_htf_bar(bar):
            self._on_htf_bar(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        self._on_signal_bar(bar, trade=True)

    def _is_htf_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.htf_bar_type:
            return True
        return self.htf_composite_bar_type is not None and bar.bar_type == self.htf_composite_bar_type

    def _on_htf_bar(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._htf_highs.append(high)
        self._htf_lows.append(low)
        length = int(self.config.fvg_length)
        if len(self._htf_highs) < length + 1:
            return
        highs = list(self._htf_highs)
        lows = list(self._htf_lows)
        curr_high = max(highs[-length:])
        prev_high = max(highs[-length - 1:-1])
        curr_low = min(lows[-length:])
        prev_low = min(lows[-length - 1:-1])
        self._bos_up = curr_high > prev_high
        self._bos_down = curr_low < prev_low
        if self._bos_up:
            self._bos_high = curr_high
        if self._bos_down:
            self._bos_low = curr_low

    def _on_signal_bar(self, bar: Bar, *, trade: bool) -> None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._daily_bars.append((open_, high, low, close))

        if not trade:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_hit(high, low, is_long=is_long)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or len(self._daily_bars) < 3:
            return

        _, h1, l1, _ = self._daily_bars[-2]
        _, h2, l2, _ = self._daily_bars[-3]
        fvg_up = low > h1 and l1 > h2
        fvg_down = high < l1 and h1 < l2

        long_sig = self._bos_up and fvg_up and close < self._bos_high and self._bos_high > 0.0
        short_sig = self._bos_down and fvg_down and close > self._bos_low and self._bos_low > 0.0

        if long_sig:
            if is_long:
                return
            side = OrderSide.BUY
        elif short_sig:
            if is_short:
                return
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, low, high, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, low=low, high=high, close=close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, low, high, close = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, low=low, high=high, close=close)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Entry-bar bracket check on a completed bar.

        A position whose side has no recorded bracket (restart, external fill) exits.
        """
        if self._bracket_side != (OrderSide.BUY if is_long else OrderSide.SELL):
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_bracket()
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

    def _enter(self, side: OrderSide, *, low: float, high: float, close: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        factor = float(self.config.stop_loss_factor)
        rr = float(self.config.risk_reward)
        range_ = high - low
        if side == OrderSide.BUY:
            self._stop_price = low * factor
            self._take_profit_price = low + range_ * rr
        else:
            self._stop_price = high * factor
            self._take_profit_price = high - range_ * rr
        self._bracket_side = side

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side = None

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
        if self.htf_composite_bar_type is not None:
            self.unsubscribe_bars(self.htf_composite_bar_type)
        elif self.htf_bar_type != self.signal_bar_type:
            self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._htf_highs.clear()
        self._htf_lows.clear()
        self._daily_bars.clear()
        self._bos_high = 0.0
        self._bos_low = 0.0
        self._bos_up = False
        self._bos_down = False
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
