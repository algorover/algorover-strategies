from __future__ import annotations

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


STRATEGY_SLUG = "mtf-ema200-trend-stack-long"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class MtfEma200TrendStackLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf1_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    htf2_bar_spec: str = "30-MINUTE-LAST-EXTERNAL"
    fast_ema_length: PositiveInt = 9
    slow_ema_length: PositiveInt = 21
    filter_ema_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.03
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfEma200TrendStackLong(Strategy):
    """MTF EMA trend stack with 200 EMA filter and percent bracket.

    FMZ index 4057 (Multi-Timeframe-Trend-Following-Strategy-with-200-EMA-Filter-Long-Only.md).
    Vote +1 when fast EMA > slow EMA on 5m/15m/30m; enter long when sum == 3 and
    close > 200 EMA on the signal (5m) feed. Exit when sum < 3, close < 200 EMA,
    or 1% stop / 3% take-profit bracket. Source TFs 5/15/30 → 5/15/30-MINUTE.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The 1% stop / 3% take-profit
    fractions are measured from the actual average fill (``avg_px_open``) on completed
    bars, so they survive a restart; a hit cancels open orders and closes reduce-only,
    latching until actually flat with nothing pending. A net position without a
    strategy position record, or an unexpected short, is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open bracket and
    exit latch.
    """

    def __init__(self, config: MtfEma200TrendStackLongConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction between 0 and 1")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self.htf1_bar_type = _derive_bar_type(config.instrument_id, config.htf1_bar_spec)
        self.htf2_bar_type = _derive_bar_type(config.instrument_id, config.htf2_bar_spec)
        fast = int(config.fast_ema_length)
        slow = int(config.slow_ema_length)
        filt = int(config.filter_ema_length)
        self._fast_5 = ExponentialMovingAverage(fast)
        self._slow_5 = ExponentialMovingAverage(slow)
        self._fast_15 = ExponentialMovingAverage(fast)
        self._slow_15 = ExponentialMovingAverage(slow)
        self._fast_30 = ExponentialMovingAverage(fast)
        self._slow_30 = ExponentialMovingAverage(slow)
        self._ema200 = ExponentialMovingAverage(filt)
        self._trend_15 = 0
        self._trend_30 = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (self.signal_bar_type, self.htf1_bar_type, self.htf2_bar_type):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf1_bar_type:
            self._advance_htf1(data)
        elif data.bar_type == self.htf2_bar_type:
            self._advance_htf2(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf1_bar_type:
            self._advance_htf1(bar)
            return
        if bar.bar_type == self.htf2_bar_type:
            self._advance_htf2(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        signals = self._advance_signal(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short is closed rather than held.
        risk_exit = is_short or (is_long and self._bracket_hit(high=high, low=low))
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None:
            return

        if signals["exit"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False

        if signals["enter"] and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance_htf1(self, bar: Bar) -> None:
        c = bar.close.as_double()
        self._fast_15.update_raw(c)
        self._slow_15.update_raw(c)
        if self._fast_15.initialized and self._slow_15.initialized:
            self._trend_15 = 1 if float(self._fast_15.value) > float(self._slow_15.value) else -1

    def _advance_htf2(self, bar: Bar) -> None:
        c = bar.close.as_double()
        self._fast_30.update_raw(c)
        self._slow_30.update_raw(c)
        if self._fast_30.initialized and self._slow_30.initialized:
            self._trend_30 = 1 if float(self._fast_30.value) > float(self._slow_30.value) else -1

    def _advance_signal(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        c = bar.close.as_double()
        self._fast_5.update_raw(c)
        self._slow_5.update_raw(c)
        self._ema200.update_raw(c)
        if not (
            self._fast_5.initialized
            and self._slow_5.initialized
            and self._ema200.initialized
        ):
            return None

        trend_5 = 1 if float(self._fast_5.value) > float(self._slow_5.value) else -1
        combined = trend_5 + self._trend_15 + self._trend_30
        ema200 = float(self._ema200.value)
        enter = combined == 3 and c > ema200
        exit_sig = combined < 3 or c < ema200

        if not trade:
            return None
        return {"enter": enter, "exit": exit_sig}

    def _bracket_hit(self, high: float, low: float) -> bool:
        """Fractional stop / take-profit from the actual average fill."""
        entry = self._strategy_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct) * 100.0
        tp = float(self.config.take_profit_pct) * 100.0
        return low * 100.0 <= entry * (100.0 - sl) or high * 100.0 >= entry * (100.0 + tp)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in (self.signal_bar_type, self.htf1_bar_type, self.htf2_bar_type):
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._fast_5.reset()
        self._slow_5.reset()
        self._fast_15.reset()
        self._slow_15.reset()
        self._fast_30.reset()
        self._slow_30.reset()
        self._ema200.reset()
        self._trend_15 = 0
        self._trend_30 = 0
        self._exit_pending = False
