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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mtf-macd-heatmap-align-bracket-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _MacdHistogram:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.hist: float | None = None
        self._prev_hist: float | None = None

    @property
    def initialized(self) -> bool:
        return self.hist is not None

    def update(self, close: float) -> None:
        self._prev_hist = self.hist
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        macd = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(macd)
        if self._signal.initialized:
            self.hist = macd - float(self._signal.value)

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.hist = None
        self._prev_hist = None


class MtfMacdHeatmapAlignBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tf1_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    tf2_bar_spec: str = "2-HOUR-LAST-EXTERNAL"
    tf3_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    tf4_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    tf5_bar_spec: str = "8-HOUR-LAST-EXTERNAL"
    macd_fast: PositiveInt = 9
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 0.00063
    take_profit_1_pct: PositiveFloat = 0.00047
    take_profit_2_pct: PositiveFloat = 0.00078
    tp1_fraction: PositiveFloat = 0.50
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfMacdHeatmapAlignBracketFlip(Strategy):
    """Five-timeframe MACD histogram alignment with dual take-profit bracket.

    FMZ index 4047 (Multi-Timeframe-MACD-Heatmap-Strategy.md).
    Executable Pine ``period: 6h``: enter long/short when all five MACD histograms flip
    bullish/bearish together; fixed stop and two take-profit levels (Pine pip literals converted
    to entry ``_pct`` for crypto). Pineconnector alerts omitted. TFs 60/120/240/480m → 1h/2h/4h/8h.
    2026-08-18: bracket ``_pct`` from Pine pip literals / ~64k BTC (40/30/50 abs, pipsize=1).

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A reversal closes the open
    position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders. The
    bracket is armed only for an approved entry; TP1 is a reduce-only partial close
    and stop/TP2 exits latch: cancel open orders and keep closing reduce-only until
    actually flat. After a restart without bracket state the bracket is rebuilt
    from the average entry.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, restart bracket rebuild and exit latch.
    """

    def __init__(self, config: MtfMacdHeatmapAlignBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < float(config.stop_loss_pct) < 1.0:
            raise ValueError("stop_loss_pct must be in (0, 1)")
        if config.tp1_fraction <= 0.0 or config.tp1_fraction > 1.0:
            raise ValueError("tp1_fraction must be in (0, 1]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        specs = (
            config.tf1_bar_spec,
            config.tf2_bar_spec,
            config.tf3_bar_spec,
            config.tf4_bar_spec,
            config.tf5_bar_spec,
        )
        self._tf_bar_types = [_derive_bar_type(config.instrument_id, s) for s in specs]
        self._macd_trackers = [
            _MacdHistogram(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
            for _ in specs
        ]
        self._prev_bull_count = 0
        self._prev_bear_count = 0
        self._stop_price = 0.0
        self._tp1_price = 0.0
        self._tp2_price = 0.0
        self._tp1_taken = False
        self._entry_price = 0.0
        self._is_long_pos = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        all_types = [self.signal_bar_type, *self._tf_bar_types]
        for bar_type in all_types:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        idx = self._tf_index(data.bar_type)
        if idx is not None:
            self._macd_trackers[idx].update(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._on_signal_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        idx = self._tf_index(bar.bar_type)
        if idx is not None:
            self._macd_trackers[idx].update(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return
        self._on_signal_bar(bar, trade=True)

    def _tf_index(self, bar_type: BarType) -> int | None:
        for i, tf in enumerate(self._tf_bar_types):
            if bar_type == tf:
                return i
        return None

    def _counts(self) -> tuple[int, int]:
        bull = bear = 0
        for tracker in self._macd_trackers:
            if not tracker.initialized or tracker.hist is None:
                continue
            if tracker.hist > 0.0:
                bull += 1
            elif tracker.hist < 0.0:
                bear += 1
        return bull, bear

    def _on_signal_bar(self, bar: Bar, *, trade: bool) -> None:
        if not all(t.initialized for t in self._macd_trackers):
            return
        signal = self._signal()
        if not trade:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if not in_position and not self._has_pending():
            self._reset_position_state()
        exit_hit = in_position and not self._exit_pending and self._stop_hit(high, low, is_long)
        if self._exit_pending or exit_hit:
            self._reset_position_state()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal == 0 or self._has_pending():
            return
        if signal == 1 and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif signal == -1 and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _signal(self) -> int:
        bull, bear = self._counts()
        bull_sig = bull == 5 and self._prev_bull_count < 5
        bear_sig = bear == 5 and self._prev_bear_count < 5
        self._prev_bull_count = bull
        self._prev_bear_count = bear
        if bull_sig:
            return 1
        if bear_sig:
            return -1
        return 0

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Stop / TP2 full exits (TP1 partial is reduce-only); rebuilt after a restart."""
        if self._stop_price <= 0.0:
            avg = self._avg_entry()
            if avg <= 0.0:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            self._arm_bracket(avg, is_long=is_long)
        if is_long:
            if low <= self._stop_price:
                return True
            if not self._tp1_taken and self._tp1_price > 0.0 and high >= self._tp1_price:
                self._close_fraction(float(self.config.tp1_fraction))
                self._tp1_taken = True
                return False
            return self._tp2_price > 0.0 and high >= self._tp2_price
        if high >= self._stop_price:
            return True
        if not self._tp1_taken and self._tp1_price > 0.0 and low <= self._tp1_price:
            self._close_fraction(float(self.config.tp1_fraction))
            self._tp1_taken = True
            return False
        return self._tp2_price > 0.0 and low <= self._tp2_price

    def _arm_bracket(self, close: float, *, is_long: bool) -> None:
        sl = float(self.config.stop_loss_pct)
        tp1 = float(self.config.take_profit_1_pct)
        tp2 = float(self.config.take_profit_2_pct)
        self._entry_price = close
        self._is_long_pos = is_long
        self._tp1_taken = False
        if is_long:
            self._stop_price = close * (1.0 - sl)
            self._tp1_price = close * (1.0 + tp1)
            self._tp2_price = close * (1.0 + tp2)
        else:
            self._stop_price = close * (1.0 + sl)
            self._tp1_price = close * (1.0 - tp1)
            self._tp2_price = close * (1.0 - tp2)

    def _reset_position_state(self) -> None:
        self._stop_price = 0.0
        self._tp1_price = 0.0
        self._tp2_price = 0.0
        self._tp1_taken = False
        self._entry_price = 0.0
        self._is_long_pos = False

    def _close_fraction(self, fraction: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self.instrument is None:
            return
        pos = positions[0]
        raw = float(pos.quantity) * fraction
        if raw <= 0.0:
            return
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if qty is None or float(qty) <= 0.0:
            return
        side = OrderSide.SELL if self._is_long_pos else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            self._arm_bracket(price, is_long=side == OrderSide.BUY)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        for bar_type in [self.signal_bar_type, *self._tf_bar_types]:
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        for tracker in self._macd_trackers:
            tracker.reset()
        self._prev_bull_count = 0
        self._prev_bear_count = 0
        self._reset_position_state()
