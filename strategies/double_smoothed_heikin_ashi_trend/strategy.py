from __future__ import annotations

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


STRATEGY_SLUG = "double-smoothed-heikin-ashi-trend"


class _PineEma:
    """Recursive EMA with the first-value seed used by Pine's ta.ema."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class DoubleSmoothedHeikinAshiTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 10
    smoothing_length: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DoubleSmoothedHeikinAshiTrend(Strategy):
    """Long-only trend strategy using double-smoothed Heikin-Ashi color changes.

    The FMZ source first EMA-smooths OHLC, derives recursive Heikin-Ashi values,
    and EMA-smooths those values again. A color change is acted on one full bar
    later: a delayed green transition enters long and a delayed red transition
    closes the long position.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the legacy full-balance ``notional_fraction`` 1.0 maps to
    ``order_fraction`` 1.0 of ``initial_capital`` x ``leverage``. The added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders, keep
    closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: DoubleSmoothedHeikinAshiTrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        first_period = int(config.ema_length)
        second_period = int(config.smoothing_length)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._open_ema = _PineEma(first_period)
        self._high_ema = _PineEma(first_period)
        self._low_ema = _PineEma(first_period)
        self._close_ema = _PineEma(first_period)
        self._ha_open_ema = _PineEma(second_period)
        self._ha_close_ema = _PineEma(second_period)
        self._previous_ha_open: float | None = None
        self._previous_ha_close: float | None = None
        self._previous_bullish: bool | None = None
        self._previous_color_change = False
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
        signal = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signal is None or self._has_pending():
            return
        if signal["sell"]:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signal["buy"] and not is_long:
            self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        smoothed_open = self._open_ema.update(bar.open.as_double())
        smoothed_high = self._high_ema.update(bar.high.as_double())
        smoothed_low = self._low_ema.update(bar.low.as_double())
        smoothed_close = self._close_ema.update(bar.close.as_double())
        if None in (smoothed_open, smoothed_high, smoothed_low, smoothed_close):
            return None

        assert smoothed_open is not None
        assert smoothed_high is not None
        assert smoothed_low is not None
        assert smoothed_close is not None
        ha_close = (smoothed_open + smoothed_high + smoothed_low + smoothed_close) / 4.0
        if self._previous_ha_open is None or self._previous_ha_close is None:
            ha_open = (smoothed_open + smoothed_close) / 2.0
        else:
            ha_open = (self._previous_ha_open + self._previous_ha_close) / 2.0
        self._previous_ha_open = ha_open
        self._previous_ha_close = ha_close

        final_open = self._ha_open_ema.update(ha_open)
        final_close = self._ha_close_ema.update(ha_close)
        if final_open is None or final_close is None:
            return None

        bullish = final_open <= final_close
        color_change = self._previous_bullish is not None and bullish != self._previous_bullish
        buy = self._previous_color_change and self._previous_bullish is True
        sell = self._previous_color_change and self._previous_bullish is False
        self._previous_bullish = bullish
        self._previous_color_change = color_change
        if not trade:
            return None
        return {"buy": buy, "sell": sell}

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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
        self._exit_pending = False
        self._open_ema.reset()
        self._high_ema.reset()
        self._low_ema.reset()
        self._close_ema.reset()
        self._ha_open_ema.reset()
        self._ha_close_ema.reset()
        self._previous_ha_open = None
        self._previous_ha_close = None
        self._previous_bullish = None
        self._previous_color_change = False
