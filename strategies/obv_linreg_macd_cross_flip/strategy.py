from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "obv-linreg-macd-cross-flip"


def _sign(value: float) -> float:
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0


def _price_on_volume_regression(prices: list[float], volumes: list[float]) -> float | None:
    length = len(prices)
    if length == 0 or length != len(volumes):
        return None
    x_mean = sum(volumes) / length
    y_mean = sum(prices) / length
    num = sum((volumes[i] - x_mean) * (prices[i] - y_mean) for i in range(length))
    den = sum((volumes[i] - x_mean) ** 2 for i in range(length))
    if den == 0.0:
        return y_mean
    slope = num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * volumes[-1]


def _vwma(source: deque[float], volumes: deque[float], length: int) -> float | None:
    if len(source) < length or len(volumes) < length:
        return None
    src_window = list(source)[-length:]
    vol_window = list(volumes)[-length:]
    vol_sum = sum(vol_window)
    if vol_sum == 0.0:
        return src_window[-1]
    return sum(v * w for v, w in zip(src_window, vol_window, strict=True)) / vol_sum


class ObvLinregMacdCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    lookback: PositiveInt = 21
    risk_tolerance: str = "LOW"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class ObvLinregMacdCrossFlip(Strategy):
    """Volume-linear-regression price forecast with dual MACD long/short flip.

    FMZ index 5159 (Linear-MACD-Unlocking-the-Magic-of-Linear-Regression-in-TradingView.md).
    Long when predicted price sits between open/close, both volume-MACD and close-MACD are
    bullish, and predicted price rises; short when volume MACD falls, both MACDs bearish,
    and close is below risk level (VWMA-smoothed predicted price when tolerance=HIGH).
    Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    Changelog 2026-08-20: fix HIGH-tolerance ``ta.vwma`` (was linear WMA); independent
    long/short entries like Pine when both fire same bar.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders; simultaneous long and short signals while flat open nothing (the
    port's two same-bar orders netted to flat). The source has no loss exit, so
    ``stop_loss_pct`` from the actual average fill (``avg_px_open``) is checked on every
    completed signal bar; it cancels open orders and closes reduce-only, latching until
    flat with nothing pending. A net position without a strategy position record is
    closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    avg_px_open stop and exit latch.
    """

    def __init__(self, config: ObvLinregMacdCrossFlipConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        lookback = int(config.lookback)
        self._prices: deque[float] = deque(maxlen=lookback)
        self._volumes: deque[float] = deque(maxlen=lookback)
        self._predicted_prices: deque[float] = deque(maxlen=lookback + 2)
        self._obvalt = 0.0
        self._prev_close: float | None = None
        self._prev_open: float | None = None
        self._prev_predicted: float | None = None
        self._vol_fast = ExponentialMovingAverage(int(config.fast_length))
        self._vol_slow = ExponentialMovingAverage(int(config.slow_length))
        self._vol_signal = ExponentialMovingAverage(int(config.signal_length))
        self._close_fast = ExponentialMovingAverage(int(config.fast_length))
        self._close_slow = ExponentialMovingAverage(int(config.slow_length))
        self._close_signal = ExponentialMovingAverage(int(config.signal_length))
        self._prev_vol_macd: float | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        enter_long, enter_short = signals
        close = bar.close.as_double()
        if enter_long and enter_short and not in_position:
            # Both same-bar entries from flat netted to no position in the source port.
            return
        side = None
        if enter_long and not is_long:
            side = OrderSide.BUY
        if enter_short and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        chng = -1.0
        if self._prev_close is not None:
            if close < self._prev_close and open_ < close:
                chng = 1.0
            elif close > self._prev_close:
                chng = 1.0
        self._obvalt += _sign(chng) * volume
        self._prev_close = close
        self._prev_open = open_

        self._prices.append(close)
        self._volumes.append(volume)
        predicted = _price_on_volume_regression(list(self._prices), list(self._volumes))
        if predicted is not None:
            self._predicted_prices.append(predicted)

        self._vol_fast.update_raw(self._obvalt)
        self._vol_slow.update_raw(self._obvalt)
        self._close_fast.update_raw(close)
        self._close_slow.update_raw(close)
        if not (
            self._vol_fast.initialized
            and self._vol_slow.initialized
            and self._close_fast.initialized
            and self._close_slow.initialized
            and predicted is not None
        ):
            return None

        vol_macd = float(self._vol_fast.value) - float(self._vol_slow.value)
        close_macd = float(self._close_fast.value) - float(self._close_slow.value)
        self._vol_signal.update_raw(vol_macd)
        self._close_signal.update_raw(close_macd)
        if not self._vol_signal.initialized or not self._close_signal.initialized:
            return None

        vol_signal = float(self._vol_signal.value)
        close_signal = float(self._close_signal.value)
        is_between = open_ < predicted < close
        macdlong = close_macd > close_signal
        macdvollong = vol_macd > vol_signal
        rising_predicted = self._prev_predicted is not None and predicted > self._prev_predicted
        long_condition = macdlong and macdvollong and is_between and rising_predicted

        risk_level = predicted
        if self.config.risk_tolerance.upper() == "HIGH":
            vwma = _vwma(
                self._predicted_prices,
                self._volumes,
                int(self.config.lookback),
            )
            if vwma is not None:
                risk_level = vwma
        macdfall = self._prev_vol_macd is not None and vol_macd < self._prev_vol_macd
        macdsell = vol_macd < vol_signal
        short_condition = (
            macdfall and macdsell and close_macd < close_signal and close < risk_level
        )

        self._prev_vol_macd = vol_macd
        self._prev_predicted = predicted
        if not trade:
            return None
        return long_condition, short_condition

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """stop_loss_pct from the actual average fill; missing record means exit."""
        entry = self._strategy_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity


    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prices.clear()
        self._volumes.clear()
        self._predicted_prices.clear()
        self._obvalt = 0.0
        self._prev_close = None
        self._prev_open = None
        self._prev_predicted = None
        self._vol_fast.reset()
        self._vol_slow.reset()
        self._vol_signal.reset()
        self._close_fast.reset()
        self._close_slow.reset()
        self._close_signal.reset()
        self._prev_vol_macd = None
        self._exit_pending = False
        self._deferred_entry = None
