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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "lwst-trend-wt-consensus-bracket"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class LwstTrendWtConsensusBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lwst_period: PositiveInt = 10
    lwst_multiplier: PositiveFloat = 3.0
    lwst_volume_length: PositiveInt = 20
    trend_length: PositiveInt = 14
    trend_threshold: PositiveFloat = 0.5
    wt_channel_length: PositiveInt = 9
    wt_average_length: PositiveInt = 12
    wt_ma_length: PositiveInt = 3
    wt_overbought: float = 53.0
    wt_oversold: float = -53.0
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 4.0
    consensus_min: PositiveInt = 2
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LwstTrendWtConsensusBracket(Strategy):
    """LWST, dual-EMA trend diff, and Wavetrend consensus with brackets.

    FMZ index 3908 (Multi-Indicator-Consensus-Trading-Strategy-Liquidity-Weighted-Trend-Signal-System.md).
    Buy when at least two of LWST trend, trend-signal, and Wavetrend signal are bullish;
    Pine ``sell_signal`` uses ``consensus_count <= -2`` but count is never negative, so
    shorts never open in source — long-only port. Entry brackets at 2% stop / 4% take-profit.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    Review 2026-08-18: drop dead short path; manifest long_only.

    Managed runtime contract: one long position, no adds. Openings go only through the
    shared capital-fraction decision with the Runtime exposure snapshot (replaces
    balance-based sizing). The stop/take-profit bracket is measured from the actual
    average entry price read from the cache on every completed bar, so it is rebuilt
    after a restart; a net position without a strategy position record is closed. Every
    exit latches (cancel open orders, keep closing reduce-only) until actually flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, actual-fill bracket and
    exit latch.
    """

    def __init__(self, config: LwstTrendWtConsensusBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.lwst_period), ma_type=MovingAverageType.WILDER)
        self._vol_sma = SimpleMovingAverage(int(config.lwst_volume_length))
        self._fast_ema = ExponentialMovingAverage(int(config.trend_length))
        self._slow_ema = ExponentialMovingAverage(int(config.trend_length) * 2)
        self._wt1_hist: deque[float] = deque(maxlen=int(config.wt_ma_length) + 2)
        self._lwst_trend = 0.0
        self._wt_signal = 0
        self._esa: float | None = None
        self._d_ema: float | None = None
        self._tci: float | None = None
        self._exit_pending = False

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
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        exit_hit = is_long and self._bracket_hit(high=high, low=low)

        signals = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        buy_sig, _sell_sig = signals
        if buy_sig and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hl2 = (high + low) / 2.0
        hlc3 = (high + low + close) / 3.0

        prev_lwst = self._lwst_trend
        if close > prev_lwst:
            self._lwst_trend = 1.0
        elif close < prev_lwst:
            self._lwst_trend = -1.0

        self._atr.update_raw(high, low, close)
        self._vol_sma.update_raw(volume)
        if not self._atr.initialized or not self._vol_sma.initialized:
            return None
        vol_weight = volume / float(self._vol_sma.value) if float(self._vol_sma.value) > 0 else 1.0
        _ = hl2 + float(self.config.lwst_multiplier) * float(self._atr.value) * vol_weight
        _ = hl2 - float(self.config.lwst_multiplier) * float(self._atr.value) * vol_weight

        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        if not self._fast_ema.initialized or not self._slow_ema.initialized:
            return None
        slow = float(self._slow_ema.value)
        trend_diff = 0.0 if slow == 0.0 else (float(self._fast_ema.value) - slow) / slow * 100.0
        if trend_diff > float(self.config.trend_threshold):
            trend_signal = 1
        elif trend_diff < -float(self.config.trend_threshold):
            trend_signal = -1
        else:
            trend_signal = 0

        ch_len = int(self.config.wt_channel_length)
        self._esa = _ema_next(self._esa, hlc3, ch_len)
        self._d_ema = _ema_next(self._d_ema, abs(hlc3 - self._esa), ch_len)
        if self._d_ema is None or self._d_ema <= 0.0:
            ci = 0.0
        else:
            ci = (hlc3 - self._esa) / (0.015 * self._d_ema)
        self._tci = _ema_next(self._tci, ci, int(self.config.wt_average_length))
        if self._tci is None:
            return None
        wt1 = self._tci
        self._wt1_hist.append(wt1)
        ma_len = int(self.config.wt_ma_length)
        if len(self._wt1_hist) < ma_len:
            return None
        wt2 = sum(list(self._wt1_hist)[-ma_len:]) / ma_len
        if wt1 > float(self.config.wt_overbought) and wt2 > float(self.config.wt_overbought):
            self._wt_signal = -1
        elif wt1 < float(self.config.wt_oversold) and wt2 < float(self.config.wt_oversold):
            self._wt_signal = 1

        consensus = (
            (1 if self._lwst_trend == 1.0 else 0)
            + (1 if trend_signal == 1 else 0)
            + (1 if self._wt_signal == 1 else 0)
        )
        if not trade:
            return (False, False)
        buy_sig = consensus >= int(self.config.consensus_min)
        return buy_sig, False

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        """Long stop/take-profit from the actual average fill; restart-safe (cache read)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        stop = float(self.config.stop_loss_pct)
        take = float(self.config.take_profit_pct)
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        return low * 100.0 <= entry * (100.0 - stop) or high * 100.0 >= entry * (100.0 + take)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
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

    def on_reset(self) -> None:
        self._atr.reset()
        self._vol_sma.reset()
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._wt1_hist.clear()
        self._lwst_trend = 0.0
        self._wt_signal = 0
        self._esa = None
        self._d_ema = None
        self._tci = None
        self._exit_pending = False
