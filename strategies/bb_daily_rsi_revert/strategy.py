from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


TakeProfitMode = Literal["central", "opposite"]


class _BollingerBands:
    def __init__(self, length: int, std_dev: float) -> None:
        self._values: deque[float] = deque(maxlen=length)
        self._std_dev = std_dev
        self.basis: float | None = None
        self.upper: float | None = None
        self.lower: float | None = None

    def update(self, close: float) -> None:
        self._values.append(close)
        if len(self._values) < self._values.maxlen:
            self.basis = self.upper = self.lower = None
            return
        basis = sum(self._values) / len(self._values)
        deviation = sqrt(sum((v - basis) ** 2 for v in self._values) / len(self._values))
        offset = self._std_dev * deviation
        self.basis = basis
        self.upper = basis + offset
        self.lower = basis - offset

    @property
    def initialized(self) -> bool:
        return self.basis is not None


class BbDailyRsiRevertConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    take_profit_mode: TakeProfitMode = "central"
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60


class BbDailyRsiRevert(Strategy):
    """Hourly RSI entries at daily Bollinger extremes with band/percent exits.

    FMZ index 3337 — Quantitative-Trading-Strategy-Based-on-Bollinger-Bands-and-RSI.md.
    Long when hourly ``close < daily lower BB`` and ``RSI < 30``; short when
    ``close > daily upper BB`` and ``RSI > 70``. Take-profit at daily middle or
    opposite band; ``2%`` stop from entry. Pine ``security(..., \"D\", bb(...))`` →
    separate daily bar feed. Signal ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbDailyRsiRevertConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = BarType.from_str(f"{config.instrument_id}-{config.daily_bar_spec}")
        self._daily_bb = _BollingerBands(int(config.bb_length), float(config.bb_mult))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._stop_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._update_daily(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._update_daily(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long:
            if signals["long_tp"] or (self._stop_price > 0.0 and close <= self._stop_price):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = 0.0
                return
        elif is_short:
            if signals["short_tp"] or (self._stop_price > 0.0 and close >= self._stop_price):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = 0.0
                return

        if not is_long and not is_short:
            if signals["long_entry"]:
                sl = float(self.config.stop_loss_pct) / 100.0
                self._stop_price = close * (1.0 - sl)
                self._enter(OrderSide.BUY, close)
            elif signals["short_entry"]:
                sl = float(self.config.stop_loss_pct) / 100.0
                self._stop_price = close * (1.0 + sl)
                self._enter(OrderSide.SELL, close)

    def _update_daily(self, bar: Bar) -> None:
        self._daily_bb.update(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._rsi.update_raw(close)
        if not self._rsi.initialized or not self._daily_bb.initialized:
            return None
        assert (
            self._daily_bb.basis is not None
            and self._daily_bb.upper is not None
            and self._daily_bb.lower is not None
        )
        rsi_pct = float(self._rsi.value) * 100.0
        long_entry = close < self._daily_bb.lower and rsi_pct < float(self.config.rsi_oversold)
        short_entry = close > self._daily_bb.upper and rsi_pct > float(self.config.rsi_overbought)
        if self.config.take_profit_mode == "central":
            long_tp = close >= self._daily_bb.basis
            short_tp = close <= self._daily_bb.basis
        else:
            long_tp = close >= self._daily_bb.upper
            short_tp = close <= self._daily_bb.lower
        if not trade:
            return None
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "long_tp": long_tp,
            "short_tp": short_tp,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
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
            emit_order_sizing_rejection(strategy_slug='bb-daily-rsi-revert', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-daily-rsi-revert', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._daily_bb = _BollingerBands(int(self.config.bb_length), float(self.config.bb_mult))
        self._rsi.reset()
        self._stop_price = 0.0
