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


class _PineEma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class BbEmaCrossBandBreakBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    ema_period: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 0.5
    take_profit_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60


class BbEmaCrossBandBreakBracketFlip(Strategy):
    """BB upper/lower break with EMA cross entries and pct brackets.

    FMZ index 4824 (Bollinger-Bands-and-EMA-Trend-Following-Strategy.md). Long on
    ``crossover(close, ema)`` with ``close > bb_upper``; short on
    ``crossunder(close, ema)`` with ``close < bb_lower``. Brackets at ``0.5%`` SL
    and ``1.0%`` TP from entry close. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Pine risk-per-trade sizing → ``notional_fraction``.
    """

    def __init__(self, config: BbEmaCrossBandBreakBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=length)
        self._ema = _PineEma(int(config.ema_period))
        self._prev_close: float | None = None
        self._prev_ema: float | None = None
        self._side: str = "flat"
        self._sl_price = 0.0
        self._tp_price = 0.0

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
        if signals is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if self._bracket_hit(high, low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_bracket()
                is_long = is_short = False

        if self._has_pending():
            return

        if signals["long"]:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._open("long", close)
        elif signals["short"]:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._open("short", close)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_ema = self._prev_ema
        self._closes.append(close)
        self._ema.update(close)
        bands = self._bands()
        long_sig = short_sig = False
        if (
            trade
            and bands is not None
            and self._ema.initialized
            and prev_close is not None
            and prev_ema is not None
        ):
            _, upper, lower = bands
            ema = float(self._ema.value)
            long_sig = _crossed_over(prev_close, prev_ema, close, ema) and close > upper
            short_sig = _crossed_under(prev_close, prev_ema, close, ema) and close < lower

        self._prev_close = close
        self._prev_ema = self._ema.value
        if bands is None or not self._ema.initialized:
            return None
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig}

    def _set_bracket(self, side: str, entry: float) -> None:
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        tp_pct = float(self.config.take_profit_pct) / 100.0
        self._side = side
        if side == "long":
            self._sl_price = entry * (1.0 - sl_pct)
            self._tp_price = entry * (1.0 + tp_pct)
        else:
            self._sl_price = entry * (1.0 + sl_pct)
            self._tp_price = entry * (1.0 - tp_pct)

    def _bracket_hit(self, high: float, low: float) -> bool:
        if self._side == "long":
            return high >= self._tp_price or low <= self._sl_price
        if self._side == "short":
            return low <= self._tp_price or high >= self._sl_price
        return False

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

    def _reset_bracket(self) -> None:
        self._side = "flat"
        self._sl_price = 0.0
        self._tp_price = 0.0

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
            emit_order_sizing_rejection(strategy_slug='bb-ema-cross-band-break-bracket-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-ema-cross-band-break-bracket-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ema.reset()
        self._prev_close = None
        self._prev_ema = None
        self._reset_bracket()
