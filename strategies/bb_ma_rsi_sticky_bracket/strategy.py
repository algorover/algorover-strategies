from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


class BbMaRsiStickyBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 45
    bb_mult: PositiveFloat = 1.0
    ma_length: PositiveInt = 90
    rsi_length: PositiveInt = 5
    rsi_upper_threshold: float = 85.0
    rsi_lower_threshold: float = 45.0
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 4.0
    warmup_days: PositiveInt = 90


class BbMaRsiStickyBracket(Strategy):
    """Sticky BB/MA/RSI breakout entries with pct brackets.

    FMZ index 3367 (Short-Term-Trading-Strategy-Based-on-Bollinger-Bands-Moving-
    Average-and-RSI.md). Executable Pine: long when ``close > upper`` and
    ``close > ma`` and ``rsi < 45``; short when ``close < lower`` and ``close < ma``
    and ``rsi > 85``; flat when neither holds (``strategy.close_all``). Brackets
    ``2%`` SL / ``4%`` TP from commission-adjusted entry approximated at signal close.
    Pine title says long-only but code trades both sides. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbMaRsiStickyBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        ma_len = int(config.ma_length)
        self._closes: deque[float] = deque(maxlen=max(bb_len, ma_len) + 2)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._long_entry = False
        self._short_entry = False
        self._entry_price = 0.0
        self._tp_price = 0.0
        self._sl_price = 0.0
        self._side: str = "flat"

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
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if self._brackets_hit(high, low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_brackets()
                self._long_entry = False
                self._short_entry = False
                is_long = is_short = False

        if signals["long_entry"] and not self._long_entry:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open("long", close)
            self._long_entry = True
            self._short_entry = False
        elif signals["short_entry"] and not self._short_entry:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open("short", close)
            self._short_entry = True
            self._long_entry = False
        elif signals["flat"]:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_brackets()
            self._long_entry = False
            self._short_entry = False

    def _bands_and_ma(self) -> tuple[float, float, float, float] | None:
        bb_len = int(self.config.bb_length)
        ma_len = int(self.config.ma_length)
        if len(self._closes) < max(bb_len, ma_len):
            return None
        closes = list(self._closes)
        bb_window = closes[-bb_len:]
        basis = sum(bb_window) / bb_len
        dev = sqrt(sum((v - basis) ** 2 for v in bb_window) / bb_len)
        offset = float(self.config.bb_mult) * dev
        ma = sum(closes[-ma_len:]) / ma_len
        return basis, basis + offset, basis - offset, ma

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._rsi.update_raw(close)
        levels = self._bands_and_ma()
        if levels is None or not self._rsi.initialized:
            return None
        _, upper, lower, ma = levels
        rsi = float(self._rsi.value) * 100.0
        long_cond = close > upper and close > ma and rsi < float(self.config.rsi_lower_threshold)
        short_cond = close < lower and close < ma and rsi > float(self.config.rsi_upper_threshold)
        if long_cond:
            long_entry, short_entry, flat = True, False, False
        elif short_cond:
            long_entry, short_entry, flat = False, True, False
        else:
            long_entry, short_entry, flat = False, False, True
        if not trade:
            return None
        return {"long_entry": long_entry, "short_entry": short_entry, "flat": flat}

    def _set_bracket(self, side: str, entry: float) -> None:
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        tp_pct = float(self.config.take_profit_pct) / 100.0
        self._entry_price = entry
        self._side = side
        if side == "long":
            self._sl_price = entry * (1.0 - sl_pct)
            self._tp_price = entry * (1.0 + tp_pct)
        else:
            self._sl_price = entry * (1.0 + sl_pct)
            self._tp_price = entry * (1.0 - tp_pct)

    def _open(self, side: str, entry: float) -> None:
        qty = self._qty(entry)
        if qty is None:
            return
        self._set_bracket(side, entry)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if side == "long" else OrderSide.SELL,
                quantity=qty,
            ),
        )

    def _brackets_hit(self, high: float, low: float) -> bool:
        if self._side == "long":
            return high >= self._tp_price or low <= self._sl_price
        if self._side == "short":
            return low <= self._tp_price or high >= self._sl_price
        return False

    def _reset_brackets(self) -> None:
        self._entry_price = 0.0
        self._tp_price = 0.0
        self._sl_price = 0.0
        self._side = "flat"

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, *, scale: float = 1.0):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                strategy_size_multiplier=float(scale),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-ma-rsi-sticky-bracket', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug='bb-ma-rsi-sticky-bracket', instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi.reset()
        self._long_entry = False
        self._short_entry = False
        self._reset_brackets()
