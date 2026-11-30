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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mtf-liquidity-sweep-trend-bracket-flip"
MIN_ATR_MULT = 0.1


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class MtfLiquiditySweepTrendBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    sweep_lookback: PositiveInt = 20
    htf_trend_lookback: PositiveInt = 10
    atr_length: PositiveInt = 14
    stop_atr_multiplier: PositiveFloat = 1.5
    take_profit_atr_multiplier: PositiveFloat = 3.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfLiquiditySweepTrendBracketFlip(Strategy):
    """Liquidity sweep entries filtered by higher-timeframe trend bias.

    FMZ index 4024 (Multi-Timeframe-Liquidity-Sweep-Trend-Confirmation-Quantitative-Trading-Strategy.md).
    Pine: low sweep + HTF trend up → long; high sweep + HTF trend down → short; ATR brackets from
    signal bar low/high. HTF ``240`` → ``4-HOUR-LAST-EXTERNAL``; chart ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Review 2026-08-18: HTF trend window now includes current HTF low.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A reversal closes the open
    position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders. The
    signal-bar ATR bracket is armed only for an approved entry; bracket exits latch:
    cancel open orders and keep closing reduce-only until actually flat. After a
    restart without bracket state it is rebuilt from the average entry and current ATR.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, restart bracket rebuild and exit latch.
    """

    def __init__(self, config: MtfLiquiditySweepTrendBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if float(config.stop_atr_multiplier) < MIN_ATR_MULT:
            raise ValueError(f"stop_atr_multiplier must be >= {MIN_ATR_MULT}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._planned_bracket: tuple[float, float] = (0.0, 0.0)
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._atr = AverageTrueRange(int(config.atr_length))
        lb = int(config.sweep_lookback)
        self._highs: deque[float] = deque(maxlen=lb + 1)
        self._lows: deque[float] = deque(maxlen=lb + 1)
        self._htf_highs: deque[float] = deque(maxlen=int(config.htf_trend_lookback) + 1)
        self._htf_lows: deque[float] = deque(maxlen=int(config.htf_trend_lookback) + 1)
        self._htf_trend = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._update_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._update_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signal = self._signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if not in_position and not self._has_pending():
            self._clear_brackets()
        exit_hit = in_position and not self._exit_pending and self._stop_hit(high, low, is_long)
        if self._exit_pending or exit_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal == 0 or self._has_pending():
            return
        atr = float(self._atr.value)
        stop_mult = float(self.config.stop_atr_multiplier)
        tp_mult = float(self.config.take_profit_atr_multiplier)
        if signal == 1 and not is_long:
            self._planned_bracket = (low - atr * stop_mult, low + atr * tp_mult)
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif signal == -1 and not is_short:
            self._planned_bracket = (high + atr * stop_mult, high - atr * tp_mult)
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _signal(self, bar: Bar) -> int:
        signals = self._advance(bar, trade=True)
        if signals is None or not self._atr.initialized:
            return 0
        buy_sig, sell_sig = signals
        if buy_sig:
            return 1
        if sell_sig:
            return -1
        return 0

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """ATR bracket from the signal bar; rebuilt from the average entry after a restart."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            avg = self._avg_entry()
            if avg <= 0.0 or not self._atr.initialized:
                # No strategy position record or no ATR: exit rather than hold unprotected.
                return True
            atr = float(self._atr.value)
            stop_dist = atr * float(self.config.stop_atr_multiplier)
            tp_dist = atr * float(self.config.take_profit_atr_multiplier)
            if is_long:
                self._stop_price, self._take_profit_price = avg - stop_dist, avg + tp_dist
            else:
                self._stop_price, self._take_profit_price = avg + stop_dist, avg - tp_dist
        return self._bracket_hit(long=is_long, high=high, low=low)

    def _update_htf(self, bar: Bar) -> None:
        self._htf_highs.appendleft(bar.high.as_double())
        self._htf_lows.appendleft(bar.low.as_double())
        lb = int(self.config.htf_trend_lookback)
        if len(self._htf_lows) < lb + 1:
            return
        htf_high = self._htf_highs[0]
        # Pine: high_tf_high > ta.highest(high_tf_low, 10) — window includes current HTF low.
        prior_lows = list(self._htf_lows)[:lb]
        self._htf_trend = 1 if htf_high > max(prior_lows) else -1

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._atr.handle_bar(bar)
        lb = int(self.config.sweep_lookback)
        liq_sweep_high = False
        liq_sweep_low = False
        if len(self._highs) >= lb:
            prev_high_max = max(list(self._highs)[:lb])
            prev_low_min = min(list(self._lows)[:lb])
            liq_sweep_high = high > prev_high_max
            liq_sweep_low = low < prev_low_min

        self._highs.appendleft(high)
        self._lows.appendleft(low)

        if not trade or not self._atr.initialized:
            return None

        buy_sig = liq_sweep_low and self._htf_trend == 1
        sell_sig = liq_sweep_high and self._htf_trend == -1
        return buy_sig, sell_sig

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
            self._stop_price, self._take_profit_price = self._planned_bracket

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
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._htf_highs.clear()
        self._htf_lows.clear()
        self._htf_trend = 0
        self._clear_brackets()
