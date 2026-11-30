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
from nautilus_trader.indicators import ExponentialMovingAverage, RelativeStrengthIndex
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-macd-rsi-bb-volume-or"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class EmaMacdRsiBbVolumeOrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 9
    slow_ema_period: PositiveInt = 21
    macd_short: PositiveInt = 12
    macd_long: PositiveInt = 26
    macd_signal: PositiveInt = 9
    rsi_period: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    bb_length: PositiveInt = 20
    bb_std_dev: PositiveFloat = 2.0
    volume_multiplier: PositiveFloat = 1.5
    volume_ma_period: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class EmaMacdRsiBbVolumeOr(Strategy):
    """EMA/MACD/RSI/Bollinger OR entries with volume confirmation.

    FMZ index 3913. Buy when any bullish leg fires with volume > 1.5x SMA(20);
    close long on any bearish leg with volume confirm. Pine ``strategy.close('Sell')``
    mismatches entry id — port closes the long position. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one long position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A bearish
    exit that coincides with a new buy closes reduce-only first and re-enters
    only once flat with no working orders. A ``stop_loss_pct`` stop from the
    actual average fill is checked on completed bars; it cancels orders and
    latches reduce-only closes until actually flat.
    """

    def __init__(self, config: EmaMacdRsiBbVolumeOrConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        cap = max(int(config.bb_length), int(config.volume_ma_period), int(config.macd_long)) + 8
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_period))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_period))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_short))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_long))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._closes: deque[float] = deque(maxlen=cap)
        self._volumes: deque[float] = deque(maxlen=cap)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None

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
        # A re-entry that could not open before the next bar is stale.
        self._pending_reversal = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        high = bar.high.as_double()
        low = bar.low.as_double()
        loss_stop = (is_long or is_short) and self._loss_stop_hit(long=is_long, high=high, low=low)
        if self._exit_pending or loss_stop or is_short:
            self._run_exit_latch(is_long, is_short)
            return
        if signals is None:
            return
        close = bar.close.as_double()
        if signals["sell"] and is_long:
            if signals["buy"] and not self._has_pending():
                # Source closes and buys on the same bar: re-enter only once flat.
                self._reverse(OrderSide.BUY, close)
            else:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if signals["buy"] and not is_long and not self._has_pending():
            self._open(OrderSide.BUY, close)

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._volumes.append(volume)
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._rsi.update_raw(close)
        if not all(
            [
                self._fast_ema.initialized,
                self._slow_ema.initialized,
                self._macd_fast.initialized,
                self._macd_slow.initialized,
                self._rsi.initialized,
            ]
        ):
            return None

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)
        fast = float(self._fast_ema.value)
        slow = float(self._slow_ema.value)
        rsi = float(self._rsi.value)

        bb_len = int(self.config.bb_length)
        vol_len = int(self.config.volume_ma_period)
        if len(self._closes) < bb_len or len(self._volumes) < vol_len:
            return None
        closes = list(self._closes)
        basis = sum(closes[-bb_len:]) / bb_len
        variance = sum((x - basis) ** 2 for x in closes[-bb_len:]) / bb_len
        stdev = variance ** 0.5
        upper = basis + float(self.config.bb_std_dev) * stdev
        lower = basis - float(self.config.bb_std_dev) * stdev
        vol_avg = sum(list(self._volumes)[-vol_len:]) / vol_len
        volume_valid = volume > vol_avg * float(self.config.volume_multiplier)

        if self._prev_fast is None or self._prev_slow is None:
            self._prev_fast = fast
            self._prev_slow = slow
            self._prev_macd = macd_line
            self._prev_signal = signal_line
            return None

        ema_bull = self._prev_fast <= self._prev_slow and fast > slow
        ema_bear = self._prev_fast >= self._prev_slow and fast < slow
        macd_bull = self._prev_macd <= self._prev_signal and macd_line > signal_line
        macd_bear = self._prev_macd >= self._prev_signal and macd_line < signal_line
        rsi_buy = rsi < float(self.config.rsi_oversold)
        rsi_sell = rsi > float(self.config.rsi_overbought)
        bb_buy = close < lower
        bb_sell = close > upper

        self._prev_fast = fast
        self._prev_slow = slow
        self._prev_macd = macd_line
        self._prev_signal = signal_line

        if not trade:
            return {"buy": False, "sell": False}

        buy = volume_valid and (ema_bull or macd_bull or rsi_buy or bb_buy)
        sell = volume_valid and (ema_bear or macd_bear or rsi_sell or bb_sell)
        return {"buy": buy, "sell": sell}

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    def _loss_stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill; fails closed without a fill price."""
        average = self._average_fill()
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the current position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._open(*pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._rsi.reset()
        self._closes.clear()
        self._volumes.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._prev_macd = None
        self._prev_signal = None
        self._pending_reversal = None
        self._exit_pending = False
