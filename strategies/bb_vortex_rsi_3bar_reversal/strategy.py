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


def _true_range(high: float, low: float, prev_close: float | None) -> float:
    if prev_close is None:
        return high - low
    return max(high - low, abs(high - prev_close), abs(low - prev_close))


class _Vortex:
    def __init__(self, period: int) -> None:
        self.period = period
        self._vmp: deque[float] = deque(maxlen=period)
        self._vmm: deque[float] = deque(maxlen=period)
        self._str: deque[float] = deque(maxlen=period)
        self.vip = 0.0
        self.vim = 0.0
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_close: float | None = None

    @property
    def initialized(self) -> bool:
        return len(self._vmp) == self.period

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_low is not None:
            self._vmp.append(abs(high - self._prev_low))
        if self._prev_high is not None:
            self._vmm.append(abs(low - self._prev_high))
        tr = _true_range(high, low, self._prev_close)
        self._str.append(tr)
        self._prev_low = low
        self._prev_high = high
        self._prev_close = close
        if len(self._vmp) < self.period or len(self._str) < self.period:
            return
        vmp = sum(self._vmp)
        vmm = sum(self._vmm)
        str_sum = sum(self._str)
        if str_sum <= 0.0:
            return
        self.vip = vmp / str_sum
        self.vim = vmm / str_sum

    def reset(self) -> None:
        self._vmp.clear()
        self._vmm.clear()
        self._str.clear()
        self.vip = 0.0
        self.vim = 0.0
        self._prev_low = None
        self._prev_high = None
        self._prev_close = None


class BbVortexRsi3barReversalConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    vortex_period: PositiveInt = 14
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    vip_long_threshold: float = 1.25
    vim_long_threshold: float = 0.7
    vip_short_threshold: float = 0.7
    vim_short_threshold: float = 1.25
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BbVortexRsi3barReversal(Strategy):
    """Three-bar BB breakout with Vortex and RSI mean-reversion entries.

    FMZ index 3368 (Multi-timeframe-Bollinger-Bands-Breakout-Strategy-Incorporating-RSI.md).
    Executable Pine: short when prior three bars closed above upper band with
    ``VIP > 1.25``, ``VIM < 0.7``, ``RSI > 70``; long symmetrically below lower
    band. Exits long when ``close > upper`` and short when ``close < lower``. Pine
    ``15m`` bar-close gate on a ``1h`` chart approximated with three consecutive
    ``1h`` closes. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbVortexRsi3barReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len + 4)
        self._upper_hist: deque[float] = deque(maxlen=4)
        self._lower_hist: deque[float] = deque(maxlen=4)
        self._close_hist: deque[float] = deque(maxlen=4)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._vortex = _Vortex(int(config.vortex_period))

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        average_open_price = self._average_open_price()
        if is_long and average_open_price is not None:
            stop_price = average_open_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            if bar.low.as_double() <= stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if is_short and average_open_price is not None:
            stop_price = average_open_price * (1.0 + float(self.config.stop_loss_pct) / 100.0)
            if bar.high.as_double() >= stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        if self._has_pending():
            return

        if signals["exit_long"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        elif signals["exit_short"] and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if signals["long"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif signals["short"] and not is_short:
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

    def _three_bar_above(self) -> bool:
        if len(self._close_hist) < 4 or len(self._upper_hist) < 4:
            return False
        closes = list(self._close_hist)
        uppers = list(self._upper_hist)
        return (
            closes[-2] > uppers[-2]
            and closes[-3] > uppers[-3]
            and closes[-4] > uppers[-4]
        )

    def _three_bar_below(self) -> bool:
        if len(self._close_hist) < 4 or len(self._lower_hist) < 4:
            return False
        closes = list(self._close_hist)
        lowers = list(self._lower_hist)
        return (
            closes[-2] < lowers[-2]
            and closes[-3] < lowers[-3]
            and closes[-4] < lowers[-4]
        )

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._rsi.update_raw(close)
        self._vortex.update(high, low, close)
        bands = self._bands()
        if bands is None or not self._rsi.initialized or not self._vortex.initialized:
            return None
        _, upper, lower = bands
        self._close_hist.append(close)
        self._upper_hist.append(upper)
        self._lower_hist.append(lower)
        rsi = float(self._rsi.value) * 100.0
        vip = self._vortex.vip
        vim = self._vortex.vim
        short_sig = (
            self._three_bar_above()
            and vip > float(self.config.vip_long_threshold)
            and vim < float(self.config.vim_long_threshold)
            and rsi > float(self.config.rsi_overbought)
        )
        long_sig = (
            self._three_bar_below()
            and vip < float(self.config.vip_short_threshold)
            and vim > float(self.config.vim_short_threshold)
            and rsi < float(self.config.rsi_oversold)
        )
        exit_long = close > upper
        exit_short = close < lower
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig, "exit_long": exit_long, "exit_short": exit_short}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

    def _average_open_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage,
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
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
                strategy_slug="bb-vortex-rsi-3bar-reversal",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-vortex-rsi-3bar-reversal",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "current_equity": current_equity,
                "current_gross_exposure": current_gross_exposure,
                "reserved_open_order_exposure": reserved_open_order_exposure,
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
        self._upper_hist.clear()
        self._lower_hist.clear()
        self._close_hist.clear()
        self._rsi.reset()
        self._vortex.reset()
