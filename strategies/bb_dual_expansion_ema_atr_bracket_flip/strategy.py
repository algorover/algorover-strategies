from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BbDualExpansionEmaAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    large_bb_length: PositiveInt = 40
    small_bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    expand_valid_length: PositiveInt = 14
    ema_length: PositiveInt = 14
    ema_smooth: PositiveInt = 3
    atr_length: PositiveInt = 14
    atr_multiple: PositiveFloat = 3.0
    risk_reward_ratio: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90


class BbDualExpansionEmaAtrBracketFlip(Strategy):
    """Nested BB expansion with 4h EMA trend filter and ATR brackets.

    FMZ index 4820 (波尔带通道动量波动策略Bollinger-Band-Momentum-Burst-Strategy.md).
    Expansion when the 40-period band sits inside the 20-period band; enter on a
    small-band basis reclaim with 4h double-EMA trend alignment; ATR(14)×3 stop and
    1.5× risk-reward take-profit frozen at entry. Source ``period: 1h`` with
    ``request.security(..., 240, ...)`` → ``1-HOUR`` signal + ``4-HOUR`` trend.
    """

    def __init__(self, config: BbDualExpansionEmaAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        if config.large_bb_length <= config.small_bb_length:
            raise ValueError("large_bb_length must exceed small_bb_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.trend_bar_type = BarType.from_str(f"{config.instrument_id}-{config.trend_bar_spec}")
        lrg = int(config.large_bb_length)
        sml = int(config.small_bb_length)
        self._closes: deque[float] = deque(maxlen=lrg + 2)
        self._expansion_flags: deque[bool] = deque(maxlen=int(config.expand_valid_length) + 2)
        self._trend_base = ExponentialMovingAverage(int(config.ema_length))
        self._trend_sig = ExponentialMovingAverage(int(config.ema_smooth))
        self._trend_up = False
        self._atr = AverageTrueRange(int(config.atr_length))
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.trend_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.trend_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.trend_bar_type:
            self._update_trend(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.trend_bar_type:
            self._update_trend(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and self._bracket_hit(long=True, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_long = False
        elif is_short and self._bracket_hit(long=False, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_short = False
        state = self._advance(bar, trade=True)
        if state is None or self._has_pending() or not self._atr.initialized:
            return
        atr_dist = float(self._atr.value) * float(self.config.atr_multiple)
        rr = float(self.config.risk_reward_ratio)
        if state["long"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._stop_price = close - atr_dist
            self._take_profit_price = close + atr_dist * rr
        elif state["short"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._stop_price = close + atr_dist
            self._take_profit_price = close - atr_dist * rr

    def _update_trend(self, close: float) -> None:
        self._trend_base.update_raw(close)
        if not self._trend_base.initialized:
            return
        self._trend_sig.update_raw(float(self._trend_base.value))
        if self._trend_sig.initialized:
            self._trend_up = float(self._trend_base.value) >= float(self._trend_sig.value)

    def _bb(self, length: int) -> tuple[float, float, float] | None:
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        self._atr.handle_bar(bar)
        lrg = self._bb(int(self.config.large_bb_length))
        sml = self._bb(int(self.config.small_bb_length))
        if lrg is None or sml is None:
            return None
        _, lrg_upper, lrg_lower = lrg
        sml_basis, sml_upper, sml_lower = sml
        expanding = lrg_upper < sml_upper and lrg_lower > sml_lower
        self._expansion_flags.append(expanding)
        is_bb_entry = any(self._expansion_flags)
        long_sig = short_sig = False
        if trade and is_bb_entry and self._trend_sig.initialized:
            long_sig = open_ < sml_basis and close > sml_basis and self._trend_up
            short_sig = open_ > sml_basis and close < sml_basis and not self._trend_up
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig}

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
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
            emit_order_sizing_rejection(strategy_slug='bb-dual-expansion-ema-atr-bracket-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-dual-expansion-ema-atr-bracket-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.trend_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._expansion_flags.clear()
        self._trend_base.reset()
        self._trend_sig.reset()
        self._trend_up = False
        self._atr.reset()
        self._clear_brackets()
