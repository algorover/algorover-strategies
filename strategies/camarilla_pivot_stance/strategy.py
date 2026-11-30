from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def camarilla_h1_l1(high: float, low: float, close: float) -> tuple[float, float]:
    spread = high - low
    h1 = 0.0916 * spread + close
    l1 = close - 0.0916 * spread
    return h1, l1


class CamarillaPivotStanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    daily_bar_spec: str = "1-DAY-LAST-INTERNAL"
    trade_reverse: bool = False
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 10


class CamarillaPivotStance(Strategy):
    """Sticky Camarilla H1/L1 stance from intraday daily security feed.

    FMZ index 3111 — 基于卡马奇拉枢轴与布林带的量化策略Camarilla-Pivot-Points-Strategy-Based-on-Bollinger-Bands.md.
    Executable Pine uses Camarilla H1/L1 (default ``BuyFrom=S1`` → short trigger H1,
    ``SellFrom=R1`` → long trigger L1) with sticky ``pos``; Bollinger plots are absent
    in code. Daily ``security`` HLC approximated via subscribed daily bars.
    Bar TF: source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: CamarillaPivotStanceConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_daily_bar_type()
        self._h1 = 0.0
        self._l1 = 0.0
        self._pos = 0

    def _resolve_daily_bar_type(self) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{self.config.daily_bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None
        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        aggregated: list[BarType] = []
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        if self.daily_composite_bar_type is None:
            self.request_bars(self.daily_bar_type, start=start)
            self.subscribe_bars(self.daily_bar_type)
        else:
            aggregated.append(self.daily_composite_bar_type)
            self.subscribe_bars(self.daily_composite_bar_type)
            self.request_aggregated_bars(aggregated, start=start)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if self._is_daily_bar(data):
            self._on_daily_bar(data)
        elif data.bar_type == self.signal_bar_type:
            self._on_signal_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if self._is_daily_bar(bar):
            self._on_daily_bar(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        self._on_signal_bar(bar, trade=True)

    def _is_daily_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.daily_bar_type:
            return True
        return self.daily_composite_bar_type is not None and bar.bar_type == self.daily_composite_bar_type

    def _on_daily_bar(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._h1, self._l1 = camarilla_h1_l1(high=high, low=low, close=close)

    def _on_signal_bar(self, bar: Bar, *, trade: bool) -> None:
        if self._h1 <= 0.0 or self._l1 <= 0.0:
            return
        close = bar.close.as_double()
        pos = self._pos
        if close > self._l1:
            pos = 1
        elif close < self._h1:
            pos = -1

        possig = pos
        if self.config.trade_reverse:
            if possig == 1:
                possig = -1
            elif possig == -1:
                possig = 1

        self._pos = pos
        if not trade or possig == 0 or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if possig == 1 and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif possig == -1 and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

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
                strategy_slug="camarilla-pivot-stance", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="camarilla-pivot-stance", instrument_id=str(self.config.instrument_id),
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
        if self.daily_composite_bar_type is not None:
            self.unsubscribe_bars(self.daily_composite_bar_type)
        elif self.daily_bar_type != self.signal_bar_type:
            self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._h1 = 0.0
        self._l1 = 0.0
        self._pos = 0

        return True
