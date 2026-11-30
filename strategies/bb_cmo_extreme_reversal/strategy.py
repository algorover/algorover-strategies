from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var ** 0.5


class BbCmoExtremeReversalConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    cmo_length: PositiveInt = 14
    cmo_overbought: float = 50.0
    cmo_oversold: float = -50.0
    warmup_days: PositiveInt = 60


class BbCmoExtremeReversal(Strategy):
    """Bollinger band extreme entries with CMO confirmation and basis exits.

    FMZ index 3090 (Advanced-Momentum-Oscillator-and-Bollinger-Bands-Quantitative-Strategy-System.md).
    Long on ``crossunder(close, lower)`` with ``cmo < -50``; short on ``crossover(close, upper)``
    with ``cmo > 50``. Exits via basis cross or opposite CMO extreme. CMO uses Pine ``ta.cmo``.
    Source ``period: 2d`` → ``1-HOUR-LAST-EXTERNAL`` (Binance has no 2d klines).
    ``notional_fraction`` replaces 10% equity default.
    """

    def __init__(self, config: BbCmoExtremeReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._basis = SimpleMovingAverage(int(config.bb_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + int(config.cmo_length) + 5)
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._prev_basis: float | None = None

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

        long_entry, short_entry, exit_long, exit_short, cmo = self._advance(bar, trade=True)
        if self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if long_entry:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
                is_long = True
                is_short = False
        if short_entry:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)
                is_short = True
                is_long = False

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and exit_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif is_short and exit_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(
        self, bar: Bar, *, trade: bool
    ) -> tuple[bool, bool, bool, bool, float]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        prev_basis = self._prev_basis

        self._closes.append(close)
        self._basis.update_raw(close)

        stdev = pine_stdev(self._closes, int(self.config.bb_length))
        long_entry = short_entry = exit_long = exit_short = False
        cmo = 0.0
        if (
            stdev is not None
            and self._basis.initialized
            and len(self._closes) >= int(self.config.cmo_length) + 1
        ):
            basis = float(self._basis.value)
            dev = float(self.config.bb_mult) * stdev
            upper = basis + dev
            lower = basis - dev

            length = int(self.config.cmo_length)
            closes = list(self._closes)
            ups = downs = 0.0
            for i in range(-length, 0):
                change = closes[i] - closes[i - 1]
                if change > 0.0:
                    ups += change
                elif change < 0.0:
                    downs -= change
            total = ups + downs
            cmo = 0.0 if total == 0.0 else 100.0 * (ups - downs) / total

            if trade and prev_close is not None and prev_lower is not None and prev_upper is not None and prev_basis is not None:
                long_entry = crossed_under(prev_close, prev_lower, close, lower) and cmo < float(
                    self.config.cmo_oversold
                )
                short_entry = crossed_over(prev_close, prev_upper, close, upper) and cmo > float(
                    self.config.cmo_overbought
                )
                exit_long = crossed_over(prev_close, prev_basis, close, basis) or cmo > float(
                    self.config.cmo_overbought
                )
                exit_short = crossed_under(prev_close, prev_basis, close, basis) or cmo < float(
                    self.config.cmo_oversold
                )

            self._prev_lower = lower
            self._prev_upper = upper
            self._prev_basis = basis

        self._prev_close = close
        return long_entry, short_entry, exit_long, exit_short, cmo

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
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-cmo-extreme-reversal', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-cmo-extreme-reversal', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
        self._prev_basis = None
