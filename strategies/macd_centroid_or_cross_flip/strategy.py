from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-centroid-or-cross-flip"


class _Ema:
    """Pine ``ta.ema``: SMA-seeded exponential moving average."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            self._seed.clear()
            return self.value
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _Rma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            self._seed.clear()
            return self.value
        self.value = (self.value * (self._period - 1) + value) / self._period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _Rsi:
    def __init__(self, period: int) -> None:
        self._avg_gain = _Rma(period)
        self._avg_loss = _Rma(period)
        self._prev: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev is None:
            self._prev = close
            return None
        delta = close - self._prev
        self._prev = close
        ag = self._avg_gain.update(max(delta, 0.0))
        al = self._avg_loss.update(max(-delta, 0.0))
        if ag is None or al is None:
            return None
        if al == 0.0:
            self.value = 100.0
            return self.value
        self.value = 100.0 - 100.0 / (1.0 + ag / al)
        return self.value

    def reset(self) -> None:
        self._avg_gain.reset()
        self._avg_loss.reset()
        self._prev = None
        self.value = None


def _stdev(values: deque[float]) -> float | None:
    n = len(values)
    if n < 2:
        return None
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / n
    return sqrt(var)


def _euclid(a: list[float], b: list[float]) -> float:
    return sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class MacdCentroidOrCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    price_ema_length: PositiveInt = 5
    volatility_length: PositiveInt = 20
    momentum_lookback: PositiveInt = 5
    momentum_ema_length: PositiveInt = 5
    rsi_length: PositiveInt = 14
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    bull_rsi_centroid: float = 60.0
    bear_rsi_centroid: float = 40.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.41


class MacdCentroidOrCrossFlip(Strategy):
    """MACD cross flip OR'd with RSI-centroid distance confirmation.

    FMZ index 4607 (技术指标距离测量与MACD反转混合量化交易策略-Technical-Indicator-Distance-Measurement-and-MACD-Reversal-Hybrid-Quantitative-Trading-Strategy.md).
    Buy when MACD crosses above signal (reversal) or that cross plus closer Euclidean
    distance to the bullish centroid; sell mirrored. Distance features besides RSI
    cancel in Pine, so the OR reduces to the MACD cross. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract (Strategy Refactor V3): openings go only through the shared
    capital-fraction decision with the Runtime exposure snapshot. A flip closes the
    opposite position reduce-only first and opens only once flat with nothing pending.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending; no entry
    on that path.
    """

    def __init__(self, config: MacdCentroidOrCrossFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._price_ema = _Ema(int(config.price_ema_length))
        self._mom_ema = _Ema(int(config.momentum_ema_length))
        self._fast = _Ema(int(config.macd_fast_length))
        self._slow = _Ema(int(config.macd_slow_length))
        self._signal = _Ema(int(config.macd_signal_length))
        self._rsi = _Rsi(int(config.rsi_length))
        lookback = max(int(config.volatility_length), int(config.momentum_lookback) + 1)
        self._closes: deque[float] = deque(maxlen=lookback)
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        buy_sig, sell_sig = self._advance(bar, trade=True)
        # A flip that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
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
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        # MACD cross up and cross down are mutually exclusive on one bar.
        if buy_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif sell_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._closes.append(close)
        price_norm = self._price_ema.update(close)
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        rsi = self._rsi.update(close)
        mom = None
        lookback = int(self.config.momentum_lookback)
        if len(self._closes) > lookback:
            mom = self._mom_ema.update(close - self._closes[-1 - lookback])
        macd_line = None
        signal_line = None
        hist = None
        if fast is not None and slow is not None:
            macd_line = fast - slow
            signal_line = self._signal.update(macd_line)
            if signal_line is not None:
                hist = macd_line - signal_line
        vol_len = int(self.config.volatility_length)
        volatility = _stdev(self._closes) if len(self._closes) >= vol_len else None
        buy_sig = sell_sig = False
        ready = (
            price_norm is not None
            and volatility is not None
            and mom is not None
            and rsi is not None
            and macd_line is not None
            and signal_line is not None
            and hist is not None
            and self._prev_macd is not None
            and self._prev_signal is not None
        )
        if trade and ready:
            feature = [price_norm, volatility, mom, rsi, macd_line, hist]
            bull = [
                close,
                volatility,
                mom,
                float(self.config.bull_rsi_centroid),
                macd_line,
                hist,
            ]
            bear = [
                close,
                volatility,
                mom,
                float(self.config.bear_rsi_centroid),
                macd_line,
                hist,
            ]
            dist_bull = _euclid(feature, bull)
            dist_bear = _euclid(feature, bear)
            cross_up = self._prev_macd <= self._prev_signal and macd_line > signal_line
            cross_down = self._prev_macd >= self._prev_signal and macd_line < signal_line
            distance_buy = dist_bull < dist_bear and cross_up
            distance_sell = dist_bear < dist_bull and cross_down
            buy_sig = distance_buy or cross_up
            sell_sig = distance_sell or cross_down
        if macd_line is not None and signal_line is not None:
            self._prev_macd = macd_line
            self._prev_signal = signal_line
        return buy_sig, sell_sig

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

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only once flat with nothing pending."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._price_ema.reset()
        self._mom_ema.reset()
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self._rsi.reset()
        self._closes.clear()
        self._prev_macd = None
        self._prev_signal = None
        self._exit_pending = False
        self._deferred_entry = None
