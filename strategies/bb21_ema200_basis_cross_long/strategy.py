from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class Bb21Ema200BasisCrossLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 200
    bb_length: PositiveInt = 21
    bb_mult: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 5.0
    partial_close_pct: PositiveFloat = 30.0
    warmup_days: PositiveInt = 90


class Bb21Ema200BasisCrossLong(Strategy):
    """Long-only BB basis cross when both bands sit above EMA200.

    FMZ index 5096 (BB21_SMA200-Trend-Following-Strategy.md). Despite the SMA200
    label, Pine uses ``ema(close, 200)``. Enter long when upper and lower Bollinger
    bands are above the EMA200 and close crosses above the BB basis. Partially
    close ``partial_close_pct`` when price exceeds entry by ``stop_loss_pct`` and
    the lower band crosses under EMA200. Full exit on percent stop or basis
    crossing under EMA200. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``;
    EMA200 may stay uninitialized within the 90-day engine window.
    """

    def __init__(self, config: Bb21Ema200BasisCrossLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._ema200 = ExponentialMovingAverage(int(config.ma_length))
        self._basis = SimpleMovingAverage(int(config.bb_length))
        self._prev_close: float | None = None
        self._prev_basis: float | None = None
        self._prev_lower: float | None = None
        self._partial_taken = False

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
        if self._has_pending():
            return
        prior_close = self._prev_close
        prior_basis = self._prev_basis
        prior_lower = self._prev_lower
        bands = self._advance(bar, trade=True)
        if bands is None:
            return
        close = bar.close.as_double()
        basis, upper, lower, ema200 = bands
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if not is_long:
            if (
                prior_close is not None
                and prior_basis is not None
                and upper > ema200
                and lower > ema200
                and prior_close <= prior_basis
                and close > basis
            ):
                self._partial_taken = False
                self._enter(close)
            return

        pos = self._open_position()
        if pos is None:
            return
        avg = float(pos.avg_px_open)
        stop_level = avg * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        tp_level = avg * (1.0 + float(self.config.stop_loss_pct) / 100.0)
        lower_cross = (
            prior_lower is not None
            and prior_lower >= ema200
            and lower < ema200
        )
        basis_cross_down = (
            prior_basis is not None
            and prior_basis >= ema200
            and basis < ema200
        )
        if close < stop_level or basis_cross_down:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._partial_taken = False
            return
        if (
            not self._partial_taken
            and close > tp_level
            and lower_cross
        ):
            self._partial_close()
            self._partial_taken = True

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float, float] | None:
        close = bar.close.as_double()
        self._ema200.update_raw(close)
        self._basis.update_raw(close)
        self._closes.append(close)
        if not self._ema200.initialized or not self._basis.initialized:
            self._prev_close = close
            return None
        if len(self._closes) < int(self.config.bb_length):
            self._prev_close = close
            return None
        basis = float(self._basis.value)
        dev = float(self.config.bb_mult) * pstdev(list(self._closes))
        upper = basis + dev
        lower = basis - dev
        ema200 = float(self._ema200.value)
        result = (basis, upper, lower, ema200)
        if trade:
            self._prev_basis = basis
            self._prev_lower = lower
        self._prev_close = close
        return result

    def _open_position(self):
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        return positions[0] if positions else None

    def _partial_close(self) -> None:
        pos = self._open_position()
        if pos is None:
            return
        qty = pos.quantity.as_double() * float(self.config.partial_close_pct) / 100.0
        if qty <= 0.0:
            return
        try:
            quantity = self.instrument.make_qty(qty, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=qty,
                ),
            )

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb21-ema200-basis-cross-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb21-ema200-basis-cross-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ema200.reset()
        self._basis.reset()
        self._prev_close = None
        self._prev_basis = None
        self._prev_lower = None
        self._partial_taken = False
