from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbCrossRevertBasisBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 3
    bb_mult: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30


class BbCrossRevertBasisBracketFlip(Strategy):
    """BB mean-reversion cross entries with basis exit and percent bracket.

    FMZ index 5234 (Adaptive-Bollinger-Bands-Mean-Reversion-Trading-Strategy.md).
    Long on ``crossover(close, lower)``; short on ``crossunder(close, upper)``;
    ``strategy.close`` on basis cross; entry ``strategy.exit`` uses 1% stop and
    2% take profit. Source ``period: 10m`` remapped to ``1-HOUR-LAST-EXTERNAL``
    with ``bb_length=round(20*10/60)=3``. Sound alerts omitted.
    """

    def __init__(self, config: BbCrossRevertBasisBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=length + 1)
        self._prev_close: float | None = None
        self._prev_basis: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._entry_price = 0.0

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

        prior_close = self._prev_close
        prior_basis = self._prev_basis
        prior_upper = self._prev_upper
        prior_lower = self._prev_lower
        state = self._advance(bar, trade=True)
        if (
            state is None
            or prior_close is None
            or prior_basis is None
            or prior_upper is None
            or prior_lower is None
        ):
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        basis, upper, lower = state
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if self._bracket_exit(is_long=is_long, high=high, low=low):
                is_long = False
                is_short = False
            elif is_long and _crossed_under(prior_close, prior_basis, close, basis):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = 0.0
                is_long = False
            elif is_short and _crossed_over(prior_close, prior_basis, close, basis):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = 0.0
                is_short = False

        if self._has_pending():
            return

        if _crossed_over(prior_close, prior_lower, close, lower):
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._open(OrderSide.BUY, close)
        elif _crossed_under(prior_close, prior_upper, close, upper):
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._open(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            return None
        basis, upper, lower = bands
        if trade:
            self._prev_close = close
            self._prev_basis = basis
            self._prev_upper = upper
            self._prev_lower = lower
        else:
            self._prev_close = close
            self._prev_basis = basis
            self._prev_upper = upper
            self._prev_lower = lower
        return basis, upper, lower

    def _open(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_price = price

    def _bracket_exit(self, *, is_long: bool, high: float, low: float) -> bool:
        entry = self._entry_price
        if entry <= 0.0:
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
            if not positions:
                return False
            entry = float(positions[0].avg_px_open)
            self._entry_price = entry

        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            hit = high >= entry * (1.0 + tp) or low <= entry * (1.0 - sl)
        else:
            hit = low <= entry * (1.0 - tp) or high >= entry * (1.0 + sl)
        if hit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
            return True
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
            emit_order_sizing_rejection(strategy_slug='bb-cross-revert-basis-bracket-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-cross-revert-basis-bracket-flip', instrument_id=str(self.config.instrument_id),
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
        self._prev_basis = None
        self._prev_upper = None
        self._prev_lower = None
        self._entry_price = 0.0
