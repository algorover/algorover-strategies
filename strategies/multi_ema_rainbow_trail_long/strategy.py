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


STRATEGY_SLUG = "multi-ema-rainbow-trail-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class MultiEmaRainbowTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_10_length: PositiveInt = 10
    ema_20_length: PositiveInt = 20
    ema_50_length: PositiveInt = 50
    ema_100_length: PositiveInt = 100
    ema_150_length: PositiveInt = 150
    ema_200_length: PositiveInt = 200
    trail_stop_pct: PositiveFloat = 0.08
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiEmaRainbowTrailLong(Strategy):
    """Six-EMA bullish stack entries with percent trailing stop.

    FMZ index 4207 (Multi-EMA-Bullish-Trend-Strategy.md). Long when EMA10/20/50 and
    EMA100/150/200 stacks align and either close crosses above EMA10 or EMA10 crosses
    above EMA20; exit via ratcheting ``close * (1 - trailStop)`` stop. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The ratcheting trail (the
    source loss exit) starts at the entry close; after a restart without trail state it is
    rebuilt from the actual average fill (``avg_px_open``) and the current close. A trail
    hit, a net position without a strategy position record, or an unexpected short
    cancels open orders and closes reduce-only, latched until actually flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open trail rebuild
    and exit latch.
    """

    def __init__(self, config: MultiEmaRainbowTrailLongConfig) -> None:
        super().__init__(config)
        if not 0.001 <= config.trail_stop_pct < 1.0:
            raise ValueError("trail_stop_pct must be at least 0.001 and below 1 (fraction)")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema10 = ExponentialMovingAverage(int(config.ema_10_length))
        self._ema20 = ExponentialMovingAverage(int(config.ema_20_length))
        self._ema50 = ExponentialMovingAverage(int(config.ema_50_length))
        self._ema100 = ExponentialMovingAverage(int(config.ema_100_length))
        self._ema150 = ExponentialMovingAverage(int(config.ema_150_length))
        self._ema200 = ExponentialMovingAverage(int(config.ema_200_length))
        self._prev_close: float | None = None
        self._prev_ema10: float | None = None
        self._prev_ema20: float | None = None
        self._trail_stop = 0.0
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
        close = bar.close.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short is closed rather than held.
        exit_hit = is_short or (is_long and self._trail_hit(close, low))
        signals = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        if signals["long"] and not is_long:
            if self._enter(OrderSide.BUY, close):
                self._trail_stop = close * (1.0 - float(self.config.trail_stop_pct))

    def _trail_hit(self, close: float, low: float) -> bool:
        position = self._strategy_position()
        if position is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        trail = float(self.config.trail_stop_pct)
        candidate = close * (1.0 - trail)
        if self._trail_stop > 0.0:
            self._trail_stop = max(candidate, self._trail_stop)
        else:
            # No trail state (e.g. restart): rebuild from the actual average fill.
            self._trail_stop = max(float(position.avg_px_open) * (1.0 - trail), candidate)
        return low <= self._trail_stop

    def _clear_exit_state(self) -> None:
        self._trail_stop = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_ema10 = self._prev_ema10
        prev_ema20 = self._prev_ema20
        for ema in (self._ema10, self._ema20, self._ema50, self._ema100, self._ema150, self._ema200):
            ema.update_raw(close)
        if not all(
            x.initialized
            for x in (self._ema10, self._ema20, self._ema50, self._ema100, self._ema150, self._ema200)
        ):
            return None
        ema10 = float(self._ema10.value)
        ema20 = float(self._ema20.value)
        ema50 = float(self._ema50.value)
        ema100 = float(self._ema100.value)
        ema150 = float(self._ema150.value)
        ema200 = float(self._ema200.value)
        long_sig = False
        if trade and prev_close is not None and prev_ema10 is not None and prev_ema20 is not None:
            stack = (
                ema10 > ema20 > ema50 and ema100 > ema150 > ema200
            )
            cross_close = _crossed_over(prev_close, prev_ema10, close, ema10)
            cross_ema = _crossed_over(prev_ema10, prev_ema20, ema10, ema20)
            long_sig = stack and (cross_close or cross_ema)
        self._prev_close = close
        self._prev_ema10 = ema10
        self._prev_ema20 = ema20
        if not trade:
            return None
        return {"long": long_sig}

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_exit_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _strategy_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for ema in (self._ema10, self._ema20, self._ema50, self._ema100, self._ema150, self._ema200):
            ema.reset()
        self._prev_close = None
        self._prev_ema10 = None
        self._prev_ema20 = None
        self._trail_stop = 0.0
        self._exit_pending = False
