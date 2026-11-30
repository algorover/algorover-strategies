from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class _OhlcBar:
    __slots__ = ("open", "high", "low", "close")

    def __init__(self, open_: float, high: float, low: float, close: float) -> None:
        self.open = open_
        self.high = high
        self.low = low
        self.close = close


class CandleEmotionCeiStanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    lookback_period: PositiveInt = 14
    long_entry_threshold: PositiveFloat = 0.1
    short_entry_threshold: PositiveFloat = 0.2
    volume_multiplier: PositiveFloat = 1.5
    cooldown_period: PositiveInt = 10
    max_holding_period: PositiveInt = 20
    loss_holding_period: PositiveInt = 10
    loss_threshold_pct: PositiveFloat = 0.02
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60


class CandleEmotionCeiStance(Strategy):
    """Candle Emotion Index crossover entries with timed exits.

    FMZ index 3673 (Candlestick-Emotion-Momentum-Trend-Trading-Strategy-Based-on-
    Quantitative-Indicators.md). CEI = average of indecision/fear/greed candle
  pattern scores; long on CEI cross above 0.1, short on cross above 0.2;
    volume-confirmed take-profit and calendar/loss exits. Source ``period: 1d``.
    """

    def __init__(self, config: CandleEmotionCeiStanceConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars: deque[_OhlcBar] = deque(maxlen=int(config.lookback_period) + 3)
        self._vol_sma = SimpleMovingAverage(int(config.lookback_period))
        self._prev_cei: float | None = None
        self._entry_price_long: float | None = None
        self._entry_price_short: float | None = None
        self._holding_long = 0
        self._holding_short = 0
        self._cooldown = 0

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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        volume = bar.volume.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long:
            self._holding_long += 1
        if is_short:
            self._holding_short += 1

        avg_vol = state["avg_volume"]
        vol_mult = float(self.config.volume_multiplier)
        long_tp = close > open_ and volume > avg_vol * vol_mult
        short_tp = close < open_ and volume > avg_vol * vol_mult

        if is_long and self._entry_price_long is not None:
            entry = self._entry_price_long
            loss_px = entry * (1.0 - float(self.config.loss_threshold_pct))
            if (
                (long_tp and close > entry)
                or (
                    self._holding_long >= int(self.config.max_holding_period)
                    and close >= entry
                )
                or (
                    self._holding_long >= int(self.config.loss_holding_period)
                    and close < loss_px
                )
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._cooldown = int(self.config.cooldown_period)
                self._holding_long = 0
                self._entry_price_long = None
                is_long = False

        if is_short and self._entry_price_short is not None:
            entry = self._entry_price_short
            loss_px = entry * (1.0 + float(self.config.loss_threshold_pct))
            if (
                (short_tp and close < entry)
                or (
                    self._holding_short >= int(self.config.max_holding_period)
                    and close <= entry
                )
                or (
                    self._holding_short >= int(self.config.loss_holding_period)
                    and close > loss_px
                )
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._cooldown = int(self.config.cooldown_period)
                self._holding_short = 0
                self._entry_price_short = None
                is_short = False

        if self._cooldown > 0:
            self._cooldown -= 1
            return
        if self._has_pending():
            return

        if state["long_signal"] and not is_long and not is_short:
            self._enter(OrderSide.BUY, close)
            self._entry_price_long = close
            self._holding_long = 0
            self._cooldown = int(self.config.cooldown_period)
        elif state["short_signal"] and not is_long and not is_short:
            self._enter(OrderSide.SELL, close)
            self._entry_price_short = close
            self._holding_short = 0
            self._cooldown = int(self.config.cooldown_period)

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        vol = bar.volume.as_double()
        self._bars.append(_OhlcBar(o, h, l, c))
        self._vol_sma.update_raw(vol)
        length = int(self.config.lookback_period)
        if len(self._bars) < length + 1 or not self._vol_sma.initialized:
            return None
        cei = self._compute_cei(length)
        prev_cei = self._prev_cei
        self._prev_cei = cei
        if not trade:
            return None
        long_sig = False
        short_sig = False
        if prev_cei is not None:
            long_sig = _crossed_over(
                prev_cei,
                float(self.config.long_entry_threshold),
                cei,
                float(self.config.long_entry_threshold),
            )
            short_sig = _crossed_over(
                prev_cei,
                float(self.config.short_entry_threshold),
                cei,
                float(self.config.short_entry_threshold),
            )
        return {
            "cei": cei,
            "long_signal": long_sig,
            "short_signal": short_sig,
            "avg_volume": float(self._vol_sma.value),
        }

    def _compute_cei(self, length: int) -> float:
        bars = list(self._bars)
        indecision = self._indecision_score(bars, length)
        fear = self._fear_score(bars, length)
        greed = self._greed_score(bars, length)
        return (indecision + fear + greed) / 3.0

    def _indecision_score(self, bars: list[_OhlcBar], length: int) -> float:
        doji = spinning = 0.0
        for i in range(1, length + 1):
            b = bars[-i]
            body = abs(b.close - b.open)
            rng = b.high - b.low
            if rng <= 0.0:
                continue
            ratio = body / rng
            if ratio < 0.1:
                doji += 1.0
            if 0.1 <= ratio < 0.3:
                spinning += 1.0
        return ((doji / length) + (spinning / length)) / 2.0

    def _fear_score(self, bars: list[_OhlcBar], length: int) -> float:
        shooting = hanging = engulf = 0.0
        for i in range(1, length + 1):
            b = bars[-i]
            body = abs(b.close - b.open)
            if body <= 0.0:
                continue
            upper = b.high - max(b.open, b.close)
            lower = min(b.open, b.close) - b.low
            if upper / body > 0.5 and lower < body:
                shooting += 1.0
            if lower / body > 0.5 and upper < body:
                hanging += 1.0
            if i + 1 <= len(bars):
                prev = bars[-i - 1]
                prev_body = abs(prev.close - prev.open)
                if prev_body > 0.0 and b.close < prev.open and b.open > prev.close:
                    if body / prev_body > 0.5:
                        engulf += 1.0
        return ((shooting / length) + (hanging / length) + (engulf / length)) / 3.0

    def _greed_score(self, bars: list[_OhlcBar], length: int) -> float:
        maru = hammer = engulf = soldiers = 0.0
        for i in range(1, length + 1):
            b = bars[-i]
            body = abs(b.close - b.open)
            rng = b.high - b.low
            if rng <= 0.0 or body <= 0.0:
                continue
            if body / rng > 0.9:
                maru += 1.0
            lower = min(b.open, b.close) - b.low
            upper = b.high - max(b.open, b.close)
            if lower / body > 0.5 and upper < body:
                hammer += 1.0
            if i + 1 <= len(bars):
                prev = bars[-i - 1]
                prev_body = abs(prev.close - prev.open)
                if prev_body > 0.0 and b.close > prev.open and b.open < prev.close:
                    if body / prev_body > 0.5:
                        engulf += 1.0
            if i + 2 <= len(bars):
                p1 = bars[-i - 1]
                p2 = bars[-i - 2]
                if (
                    b.close > b.open
                    and p1.close > p1.open
                    and p2.close > p2.open
                    and b.close > p1.close
                    and p1.close > p2.close
                ):
                    soldiers += 1.0
        return ((maru / length) + (hammer / length) + (engulf / length) + (soldiers / length)) / 4.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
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
                strategy_slug="candle-emotion-cei-stance", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="candle-emotion-cei-stance", instrument_id=str(self.config.instrument_id),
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
        self._bars.clear()
        self._vol_sma.reset()
        self._prev_cei = None
        self._entry_price_long = None
        self._entry_price_short = None
        self._holding_long = 0
        self._holding_short = 0
        self._cooldown = 0

        return True
