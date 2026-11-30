from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-indicator-ema-score-flip"


def _stoch_k(highs: deque[float], lows: deque[float], closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    window_high = max(list(highs)[-length:])
    window_low = min(list(lows)[-length:])
    close = closes[-1]
    if window_high == window_low:
        return 50.0
    return 100.0 * (close - window_low) / (window_high - window_low)


def _sma(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    seq = list(values)[-length:]
    return sum(seq) / length


def _bollinger(closes: deque[float], length: int, mult: float) -> tuple[float, float, float] | None:
    if len(closes) < length:
        return None
    seq = list(closes)[-length:]
    basis = sum(seq) / length
    dev = mult * pstdev(seq)
    return basis, basis + dev, basis - dev


def _score_rsi(rsi: float) -> float:
    if rsi < 20.0:
        return 2.0
    if 50.0 < rsi < 80.0:
        return 1.0
    if rsi > 80.0:
        return -2.0
    if 20.0 < rsi < 50.0:
        return -1.0
    return 0.0


class MultiIndicatorEmaScoreFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 80
    occ_length: PositiveInt = 15
    rsi_length: PositiveInt = 2
    stoch_k_length: PositiveInt = 11
    stoch_smooth_length: PositiveInt = 3
    bb_length: PositiveInt = 10
    bb_std_dev: PositiveFloat = 2.0
    long_entry_threshold: PositiveFloat = 7.0
    long_exit_threshold: PositiveFloat = 3.0
    short_entry_threshold: PositiveFloat = 7.0
    short_exit_threshold: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class MultiIndicatorEmaScoreFlip(Strategy):
    """Composite indicator trigger score with long/short entries and soft exits.

    FMZ index 4260 (Multi-Indicator-EMA-Strategy.md). Sums weighted EMA, MACD,
    open-close spread, RSI, Stochastic and Bollinger scores; enters long when
    ``trigger >= 7``, closes long below ``3``, enters short at ``<= -7`` and
    closes short above ``-3``. Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.
    Momentum and OBV in Pine are plot-only. Managed ``order_fraction`` sizing replaces Pine sizing.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source has no loss exit, so ``stop_loss_pct`` from the actual
    average fill (``avg_px_open``) is checked on every completed signal bar; it cancels
    open orders and closes reduce-only, latching until flat with nothing pending. A net
    position without a strategy position record is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    avg_px_open stop and exit latch.
    """

    def __init__(self, config: MultiIndicatorEmaScoreFlipConfig) -> None:
        super().__init__(config)
        if config.long_exit_threshold >= config.long_entry_threshold:
            raise ValueError("long_exit_threshold must be below long_entry_threshold")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._occ_close = ExponentialMovingAverage(int(config.occ_length))
        self._occ_open = ExponentialMovingAverage(int(config.occ_length))
        self._macd_fast = ExponentialMovingAverage(12)
        self._macd_slow = ExponentialMovingAverage(26)
        self._macd_signal = ExponentialMovingAverage(9)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        cap = max(int(config.ema_length), int(config.stoch_k_length) + int(config.stoch_smooth_length)) + 5
        self._closes: deque[float] = deque(maxlen=cap)
        self._opens: deque[float] = deque(maxlen=cap)
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stoch_smooth_length) + 2)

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar=bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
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
        long_entry, close_long, short_entry, close_short = signals
        closing = False
        if close_long and is_long:
            closing, is_long = True, False
        if close_short and is_short:
            closing, is_short = True, False
        side = None
        if long_entry and not is_long:
            side = OrderSide.BUY
        elif short_entry and not is_short:
            side = OrderSide.SELL
        if not closing and side is None:
            return
        close = bar.close.as_double()
        if closing or is_long or is_short:
            # Close first; the opposite entry opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _advance(
        self, *, bar: Bar, trade: bool
    ) -> tuple[bool, bool, bool, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._opens.append(open_)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        self._ema.update_raw(close)
        self._occ_close.update_raw(close)
        self._occ_open.update_raw(open_)
        self._macd_fast.update_raw(close)
        if not self._macd_fast.initialized:
            return (False, False, False, False) if trade else None
        self._macd_slow.update_raw(close)
        if not self._macd_slow.initialized:
            return (False, False, False, False) if trade else None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        self._rsi.update_raw(close)

        raw_k = _stoch_k(self._highs, self._lows, self._closes, int(self.config.stoch_k_length))
        if raw_k is None:
            return (False, False, False, False) if trade else None
        self._raw_stoch.append(raw_k)
        stoch = _sma(self._raw_stoch, int(self.config.stoch_smooth_length))
        bands = _bollinger(self._closes, int(self.config.bb_length), float(self.config.bb_std_dev))

        if not all(
            (
                self._ema.initialized,
                self._occ_close.initialized,
                self._occ_open.initialized,
                self._macd_signal.initialized,
                self._rsi.initialized,
                stoch is not None,
                bands is not None,
            )
        ):
            return (False, False, False, False) if trade else None

        _, upper, lower = bands
        ema_var = 3.0 if close > float(self._ema.value) else -3.0
        macd_var = 3.0 if macd_line > float(self._macd_signal.value) else -3.0
        occ = float(self._occ_close.value) - float(self._occ_open.value)
        occ_var = 3.0 if occ > 0.0 else -3.0
        rsi_var = _score_rsi(self._rsi.value * 100.0)
        stoch_var = 2.0 if stoch < 20.0 else (-2.0 if stoch > 80.0 else 0.0)
        bb_var = 2.0 if close < lower else (-2.0 if close > upper else 0.0)
        trigger = ema_var + macd_var + occ_var + rsi_var + stoch_var + bb_var

        long_entry = trigger >= float(self.config.long_entry_threshold)
        close_long = trigger < float(self.config.long_exit_threshold)
        short_entry = trigger <= -float(self.config.short_entry_threshold)
        close_short = trigger > -float(self.config.short_exit_threshold)
        return long_entry, close_long, short_entry, close_short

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
        self._ema.reset()
        self._occ_close.reset()
        self._occ_open.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._rsi.reset()
        self._closes.clear()
        self._opens.clear()
        self._highs.clear()
        self._lows.clear()
        self._raw_stoch.clear()
        self._exit_pending = False
        self._deferred_entry = None
