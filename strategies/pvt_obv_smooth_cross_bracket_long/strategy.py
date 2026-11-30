from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "pvt-obv-smooth-cross-bracket-long"


def _sma(values: deque[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class PvtObvSmoothCrossBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smoothing_length: PositiveInt = 20
    indicator_limit: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PvtObvSmoothCrossBracketLong(Strategy):
    """Long-only PVT/OBV smoothed-diff crossover with signal-bar bracket.

    FMZ index 5569 (量化交易策略之双均线突破策略Quantitative-Trading-Strategy-Based-on-Double-Moving-Average-Crossover.md).
    Executable Pine uses combined ``(pvt_diff + obv_diff) / 2`` crossing ``Limit``,
    not the commented EMA crossover block. Long only while flat; bracket stop at
    ``low * (1 - stop_loss_pct)`` and take profit at ``high * (1 + take_profit_pct)``
    on the entry bar. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Pine ``default_qty_value=100`` percent-of-equity was ported as a notional
    fraction; the preset traded 0.3.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (``order_fraction``
    maps the preset notional fraction 0.3, not compounding equity). The source
    bracket is kept; after a restart it is rebuilt from the actual average entry,
    and a net position without a strategy position record is closed. Bracket exits
    latch until flat with nothing pending.
    """

    def __init__(self, config: PvtObvSmoothCrossBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction of at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_close: float | None = None
        self._obv = 0.0
        self._pvt = 0.0
        self._obv_window: deque[float] = deque(maxlen=int(config.smoothing_length))
        self._pvt_window: deque[float] = deque(maxlen=int(config.smoothing_length))
        self._prev_indicator: float | None = None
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
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)

        long_sig = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = False
        if long_sig is None or self._has_pending():
            return

        if long_sig and not is_long and not self.portfolio.is_net_short(self.config.instrument_id):
            close = bar.close.as_double()
            if self._enter(OrderSide.BUY, close):
                self._stop_price = low * (1.0 - float(self.config.stop_loss_pct))
                self._take_profit_price = high * (1.0 + float(self.config.take_profit_pct))

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        if prev_close is not None:
            change = close - prev_close
            sign = 1.0 if change > 0.0 else (-1.0 if change < 0.0 else 0.0)
            self._obv += sign * volume
            if prev_close != 0.0:
                self._pvt += (change / prev_close) * volume
        self._prev_close = close

        self._obv_window.append(self._obv)
        self._pvt_window.append(self._pvt)
        length = int(self.config.smoothing_length)
        if len(self._obv_window) < length:
            return None

        obv_ma = _sma(self._obv_window)
        pvt_ma = _sma(self._pvt_window)
        if obv_ma is None or pvt_ma is None:
            return None
        obv_diff = 0.0 if self._obv == 0.0 else (self._obv - obv_ma) * 100.0 / self._obv
        pvt_diff = 0.0 if self._pvt == 0.0 else (self._pvt - pvt_ma) * 100.0 / self._pvt
        indicator = (pvt_diff + obv_diff) / 2.0

        long_sig = False
        if trade and self._prev_indicator is not None:
            limit = float(self.config.indicator_limit)
            long_sig = _crossed_over(self._prev_indicator, limit, indicator, limit)
        self._prev_indicator = indicator
        return long_sig if trade else None

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            # A net position without a strategy position record (or a short this
            # long-only strategy never opens): exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            # Restart without bracket state: rebuild the source bracket from the actual fill.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct))
            self._take_profit_price = entry * (1.0 + float(self.config.take_profit_pct))
        stop_hit = self._stop_price > 0.0 and low <= self._stop_price
        tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
        return stop_hit or tp_hit

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._prev_close = None
        self._obv = 0.0
        self._pvt = 0.0
        self._obv_window.clear()
        self._pvt_window.clear()
        self._prev_indicator = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
