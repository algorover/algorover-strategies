from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Wma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._values: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> float | None:
        self._values.append(src)
        if len(self._values) < self._length:
            return None
        weights = range(1, self._length + 1)
        self.value = sum(v * w for v, w in zip(self._values, weights)) / sum(weights)
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class BbWmaBandTrailBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    reversal_entry: bool = True
    use_trailing_stop: bool = True
    trail_offset_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 4.0
    warmup_days: PositiveInt = 90


class BbWmaBandTrailBracketFlip(Strategy):
    """WMA Bollinger high/low band cross with reversal toggle and trail bracket.

    FMZ index 4927 (玻尔兰德波带跟踪策略Bollinger-Band-Tracking-Strategy.md).
    Pine: ``basis = wma(close, len)``; ``upper/lower = basis ± mult*stdev(close, len)``
    where ``stdev`` is population stdev around the close SMA, not around the WMA basis.
    ``u = crossover(high, upper)``; ``d = crossunder(low, lower)``. Default
    ``reversal_entry=true``: long on ``d``, short on ``u``; trend mode inverts.
    ``strategy.exit`` uses ``profit=limit`` with ``trail_offset=stop`` (ticks in Pine)
    or fixed ``loss=stop``; tick inputs mapped to ``*_pct`` of price for crypto.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    Review 2026-08-20: stdev uses close SMA center (Pine ``stdev(close,len)``), not WMA basis.
    """

    def __init__(self, config: BbWmaBandTrailBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._wma = _Wma(bb_len)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._entry_price = 0.0
        self._trail_peak = 0.0
        self._trail_stop = 0.0
        self._take_profit = 0.0
        self._side = "flat"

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
            self._refresh_bracket_from_position(long=is_long)
            if self._manage_bracket(high, low, long=is_long):
                is_long = is_short = False

        if self._has_pending():
            return

        if signals["long"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open("long", close)
        elif signals["short"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open("short", close)

    def _bands(self) -> tuple[float, float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len or not self._wma.initialized:
            return None
        basis = float(self._wma.value)
        window = list(self._closes)[-bb_len:]
        mean_close = sum(window) / bb_len
        dev = float(self.config.bb_mult) * sqrt(
            sum((v - mean_close) ** 2 for v in window) / bb_len
        )
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prior_high = self._prev_high
        prior_low = self._prev_low
        prior_upper = self._prev_upper
        prior_lower = self._prev_lower
        self._closes.append(close)
        self._wma.update(close)
        bands = self._bands()
        long_sig = short_sig = False
        if bands is not None:
            _, upper, lower = bands
            if (
                prior_high is not None
                and prior_low is not None
                and prior_upper is not None
                and prior_lower is not None
            ):
                upper_break = _crossed_over(prior_high, prior_upper, high, upper)
                lower_break = _crossed_under(prior_low, prior_lower, low, lower)
                if self.config.reversal_entry:
                    long_sig = lower_break
                    short_sig = upper_break
                else:
                    long_sig = upper_break
                    short_sig = lower_break
            self._prev_upper = upper
            self._prev_lower = lower
        self._prev_high = high
        self._prev_low = low
        if bands is None or not trade:
            return None
        return {"long": long_sig, "short": short_sig}

    def _open(self, side: str, entry: float) -> None:
        qty = self._qty(entry)
        if qty is None:
            return
        tp_pct = float(self.config.take_profit_pct) / 100.0
        if side == "long":
            self._take_profit = entry * (1.0 + tp_pct)
            if self.config.use_trailing_stop:
                offset = entry * (float(self.config.trail_offset_pct) / 100.0)
                self._trail_stop = entry - offset
            else:
                loss = entry * (float(self.config.stop_loss_pct) / 100.0)
                self._trail_stop = entry - loss
        else:
            self._take_profit = entry * (1.0 - tp_pct)
            if self.config.use_trailing_stop:
                offset = entry * (float(self.config.trail_offset_pct) / 100.0)
                self._trail_stop = entry + offset
            else:
                loss = entry * (float(self.config.stop_loss_pct) / 100.0)
                self._trail_stop = entry + loss
        self._entry_price = entry
        self._trail_peak = entry
        self._side = side
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if side == "long" else OrderSide.SELL,
                quantity=qty,
            ),
        )

    def _manage_bracket(self, high: float, low: float, *, long: bool) -> bool:
        if self.config.use_trailing_stop:
            offset = self._entry_price * (float(self.config.trail_offset_pct) / 100.0)
            if long:
                self._trail_peak = max(self._trail_peak, high)
                self._trail_stop = max(self._trail_stop, self._trail_peak - offset)
            else:
                self._trail_peak = min(self._trail_peak, low)
                self._trail_stop = min(self._trail_stop, self._trail_peak + offset)
        if long:
            if high >= self._take_profit or low <= self._trail_stop:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_bracket()
                return True
        elif high >= self._trail_stop or low <= self._take_profit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_bracket()
            return True
        return False

    def _refresh_bracket_from_position(self, *, long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        entry = float(positions[0].avg_px_open)
        side = "long" if long else "short"
        if (
            self._side == side
            and self._entry_price > 0.0
            and abs(self._entry_price - entry) <= max(1e-12, entry * 1e-9)
        ):
            return
        self._entry_price = entry
        self._trail_peak = entry
        self._side = side
        tp_pct = float(self.config.take_profit_pct) / 100.0
        trail_pct = float(self.config.trail_offset_pct) / 100.0
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        if long:
            self._take_profit = entry * (1.0 + tp_pct)
            self._trail_stop = entry * (1.0 - (trail_pct if self.config.use_trailing_stop else stop_pct))
        else:
            self._take_profit = entry * (1.0 - tp_pct)
            self._trail_stop = entry * (1.0 + (trail_pct if self.config.use_trailing_stop else stop_pct))

    def _clear_bracket(self) -> None:
        self._entry_price = 0.0
        self._trail_peak = 0.0
        self._trail_stop = 0.0
        self._take_profit = 0.0
        self._side = "flat"

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-wma-band-trail-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-wma-band-trail-bracket-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._wma.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_upper = None
        self._prev_lower = None
        self._clear_bracket()
