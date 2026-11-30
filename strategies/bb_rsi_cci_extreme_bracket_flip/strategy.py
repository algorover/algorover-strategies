from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _mean_dev(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return sum(abs(v - mean) for v in values) / len(values)


class BbRsiCciExtremeBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_long_threshold: float = 33.0
    rsi_short_threshold: float = 70.0
    cci_length: PositiveInt = 20
    cci_long_threshold: float = -215.0
    cci_short_threshold: float = 250.0
    take_profit_usdt: PositiveFloat = 600.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BbRsiCciExtremeBracketFlip(Strategy):
    """BB, RSI, and CCI triple extreme bracket flip.

    FMZ index 4447 (布林带RSI指标的CCI均线交叉策略Quantitative-Strategy-Bollinger-Bands-RSI-
    CCI-Crossover-Strategy.md). Pine long: ``close < lower``, ``rsi < 33``, ``cci < -215``;
    short symmetric with ``cci > 250``; ``strategy.exit`` profit 600 USDT via
    ``take_profit_usdt``. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-19: Pine ``profit=600`` is quote-currency PnL, not a price
    percent; evaluate take-profit with open quantity and entry average.
    """

    def __init__(self, config: BbRsiCciExtremeBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        cci_len = int(config.cci_length)
        self._closes: deque[float] = deque(maxlen=max(bb_len, cci_len))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._real_loss_exit(close):
            return
        if is_long or is_short:
            if self._take_profit_hit(high=high, low=low, is_long=is_long, is_short=is_short):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
                is_short = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        buy, sell = signals
        if buy and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif sell and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        dev = sqrt(sum((v - basis) ** 2 for v in window) / bb_len)
        offset = float(self.config.bb_mult) * dev
        return basis, basis + offset, basis - offset

    def _cci(self) -> float | None:
        cci_len = int(self.config.cci_length)
        if len(self._closes) < cci_len:
            return None
        window = list(self._closes)[-cci_len:]
        ma = sum(window) / cci_len
        md = _mean_dev(window)
        if md <= 0.0:
            return 0.0
        return (window[-1] - ma) / (0.015 * md)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._rsi.update_raw(close)
        bands = self._bands()
        cci = self._cci()
        if bands is None or cci is None or not self._rsi.initialized:
            return None
        _, upper, lower = bands
        rsi = float(self._rsi.value)
        buy = (
            close < lower
            and rsi < float(self.config.rsi_long_threshold)
            and cci < float(self.config.cci_long_threshold)
        )
        sell = (
            close > upper
            and rsi > float(self.config.rsi_short_threshold)
            and cci > float(self.config.cci_short_threshold)
        )
        if not trade:
            return None
        return buy, sell

    def _take_profit_hit(self, *, high: float, low: float, is_long: bool, is_short: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return False
        position = positions[0]
        qty = abs(float(position.quantity))
        entry = float(position.avg_px_open)
        target = float(self.config.take_profit_usdt)
        if is_long:
            return (high - entry) * qty >= target
        if is_short:
            return (entry - low) * qty >= target
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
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
                strategy_slug="bb-rsi-cci-extreme-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-cci-extreme-bracket-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _real_loss_exit(self, close: float) -> bool:
        """Flatten after an adverse completed-bar move from the actual fill average."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        average = float(positions[0].avg_px_open)
        if self.portfolio.is_net_long(self.config.instrument_id) and close <= average * (
            1.0 - float(self.config.stop_loss_pct) / 100.0
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self.portfolio.is_net_short(self.config.instrument_id) and close >= average * (
            1.0 + float(self.config.stop_loss_pct) / 100.0
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi.reset()
