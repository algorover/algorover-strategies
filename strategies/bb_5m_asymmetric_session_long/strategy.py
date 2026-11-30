from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class Bb5mAsymmetricSessionLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 100
    mult_upper: PositiveFloat = 3.0
    mult_lower: PositiveFloat = 1.0
    session_close_hour: PositiveInt = 15
    warmup_days: PositiveInt = 30


class Bb5mAsymmetricSessionLong(Strategy):
    """Long-only asymmetric Bollinger breakout with session flat exit.

    FMZ index 4436 (Bollinger-5-Minute-Breakout-Intraday-Trading-Strategy.md).
    ``crossover(close, upperBand)`` entry; ``crossunder(close, lowerBand)`` or
    bar hour >= ``session_close_hour`` exit. Bands: SMA(100) ± {3,1}×stdev.
    Source chart 5m → ``5-MINUTE-LAST-EXTERNAL`` (backtest header ``1d`` ignored).
    Review 2026-08-19: session flat uses ``minute > 0`` at close hour (not ``ts_event > 0``).
    """

    def __init__(self, config: Bb5mAsymmetricSessionLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.length))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None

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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prior_close = self._prev_close
        prior_upper = self._prev_upper
        prior_lower = self._prev_lower
        bands = self._advance(bar.close.as_double(), trade=True)
        if bands is None or prior_close is None or prior_upper is None or prior_lower is None:
            return

        upper, lower = bands
        close = bar.close.as_double()
        long_entry = prior_close <= prior_upper and close > upper
        long_exit = prior_close >= prior_lower and close < lower
        session_exit = self._session_exit(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and (long_exit or session_exit):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False

        if long_entry and not is_long and not self._has_pending():
            self._enter(close)

    def _session_exit(self, bar: Bar) -> bool:
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        close_hour = int(self.config.session_close_hour)
        return dt.hour > close_hour or (dt.hour == close_hour and dt.minute > 0)

    def _advance(self, close: float, *, trade: bool) -> tuple[float, float] | None:
        self._closes.append(close)
        length = int(self.config.length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)
        basis = sum(window) / length
        variance = sum((x - basis) ** 2 for x in window) / length
        stdev = variance**0.5
        upper = basis + float(self.config.mult_upper) * stdev
        lower = basis - float(self.config.mult_lower) * stdev
        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        return upper, lower

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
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
                strategy_slug="bb-5m-asymmetric-session-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-5m-asymmetric-session-long",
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
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
