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


class BbBasisPyramidAddFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 12
    bb_mult: PositiveFloat = 2.0
    add_factor: PositiveFloat = 0.98
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90


class BbBasisPyramidAddFlip(Strategy):
    """BB outer-band entries with a basis-cross pyramid add and opposite-band exit.

    FMZ index 4465 (布林带动态止盈与动态加仓策略-Bollinger-Band-Dynamic-Take-Profit-
    and-Dynamic-Position-Adding-Strategy.md). Long when ``close < lower`` while
    flat; after ``crossover(close, basis)`` add when price returns below the
    lower band and ``close < avg * add_factor``. Close longs when ``close >
    upper`` and reverse to short on that same bar. Short add uses the source
    comparison ``close > avg * add_factor``. Pine ``strategy()`` omits
    pyramiding (TV default 0 would ignore extra same-direction entries); the
    explicit second ``strategy.entry`` is kept, and same-direction re-entry
    while already positioned is skipped. Offset input is plot-only. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbBasisPyramidAddFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._prev_close: float | None = None
        self._prev_basis: float | None = None
        self._entry_made = False
        self._basis_crossed = False
        self._upper_crossed = False
        self._lower_crossed = False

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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        close, upper, lower, cross_up_basis, cross_dn_basis = state
        pending = self._has_pending()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        avg = self._avg_px()
        add = float(self.config.add_factor)
        just_closed_long = False

        if (
            close < lower
            and not self._entry_made
            and not is_long
            and self.config.allow_long
            and not pending
        ):
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False
            self._enter(OrderSide.BUY, close)
            self._entry_made = True
            is_long = True
        if cross_up_basis and self._entry_made and not self._upper_crossed:
            self._basis_crossed = True
        if close > upper:
            self._upper_crossed = True
        if (
            close < lower
            and self._entry_made
            and self._basis_crossed
            and not self._upper_crossed
            and avg is not None
            and close < avg * add
            and self.config.allow_long
            and not pending
        ):
            self._enter(OrderSide.BUY, close)
            self._basis_crossed = False
        if close > upper:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
                just_closed_long = True
            self._entry_made = False
            self._basis_crossed = False
            self._upper_crossed = False

        if (
            close > upper
            and not self._entry_made
            and not is_short
            and self.config.allow_short
            and (not pending or just_closed_long)
        ):
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._entry_made = True
            is_short = True
        if cross_dn_basis and self._entry_made and not self._lower_crossed:
            self._basis_crossed = True
        if close < lower:
            self._lower_crossed = True
        if (
            close > upper
            and self._entry_made
            and self._basis_crossed
            and not self._lower_crossed
            and avg is not None
            and close > avg * add
            and self.config.allow_short
            and not pending
        ):
            self._enter(OrderSide.SELL, close)
            self._basis_crossed = False
        if close < lower:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_made = False
            self._basis_crossed = False
            self._upper_crossed = False

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[float, float, float, bool, bool] | None:
        close = bar.close.as_double()
        prior_close = self._prev_close
        prior_basis = self._prev_basis
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            self._prev_close = close
            return None
        basis, upper, lower = bands
        cross_up = (
            prior_close is not None
            and prior_basis is not None
            and prior_close <= prior_basis
            and close > basis
        )
        cross_dn = (
            prior_close is not None
            and prior_basis is not None
            and prior_close >= prior_basis
            and close < basis
        )
        self._prev_close = close
        self._prev_basis = basis
        if not trade:
            return None
        return close, upper, lower, cross_up, cross_dn

    def _avg_px(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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
            emit_order_sizing_rejection(strategy_slug='bb-basis-pyramid-add-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-basis-pyramid-add-flip', instrument_id=str(self.config.instrument_id),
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
        self._entry_made = False
        self._basis_crossed = False
        self._upper_crossed = False
        self._lower_crossed = False
