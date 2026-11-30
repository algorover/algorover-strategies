from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from math import isfinite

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


def _sma(values: list[float | None], length: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    for index in range(length - 1, len(values)):
        window = values[index - length + 1 : index + 1]
        if all(value is not None for value in window):
            result[index] = sum(float(value) for value in window) / length
    return result


def _ema(values: list[float], length: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if len(values) < length:
        return result
    value = sum(values[:length]) / length
    result[length - 1] = value
    alpha = 2.0 / (length + 1.0)
    for index in range(length, len(values)):
        value = alpha * values[index] + (1.0 - alpha) * value
        result[index] = value
    return result


def _rma(values: list[float], length: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if len(values) < length:
        return result
    value = sum(values[:length]) / length
    result[length - 1] = value
    for index in range(length, len(values)):
        value = (value * (length - 1) + values[index]) / length
        result[index] = value
    return result


def _last_pair(values: list[float | None]) -> tuple[float | None, float | None]:
    if len(values) < 2:
        return None, None
    return values[-1], values[-2]


def _rating_direction(rating: float) -> int:
    """Return the FMZ long-short direction for a completed rating."""
    if rating > 0:
        return 1
    if rating < 0:
        return -1
    return 0


@dataclass(frozen=True)
class RatingSnapshot:
    moving_average_rating: float
    oscillator_rating: float
    rating: float


class RatingSignalModel:
    """Calculate the source ratings from completed four-hour OHLCV bars.

    The source labels several averages as EMA, HMA, or VWMA but routes all of
    them through its SMA helper. This model intentionally retains that behavior.
    """

    def __init__(
        self,
        *,
        rsi_length: int,
        stoch_k: int,
        stoch_d: int,
        stoch_smooth: int,
        cci_length: int,
        momentum_length: int,
        macd_fast: int,
        macd_slow: int,
        adx_smoothing: int,
        di_length: int,
        bbp_ema_length: int,
        wpr_length: int,
        uo_length_1: int,
        uo_length_2: int,
        uo_length_3: int,
    ) -> None:
        self.rsi_length = rsi_length
        self.stoch_k = stoch_k
        self.stoch_d = stoch_d
        self.stoch_smooth = stoch_smooth
        self.cci_length = cci_length
        self.momentum_length = momentum_length
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.adx_smoothing = adx_smoothing
        self.di_length = di_length
        self.bbp_ema_length = bbp_ema_length
        self.wpr_length = wpr_length
        self.uo_lengths = (uo_length_1, uo_length_2, uo_length_3)
        self.opens: list[float] = []
        self.highs: list[float] = []
        self.lows: list[float] = []
        self.closes: list[float] = []
        self.volumes: list[float] = []

    def update(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> RatingSnapshot | None:
        self.opens.append(open_)
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)
        self.volumes.append(volume)
        if len(self.closes) < 200:
            return None
        return self._snapshot()

    def _snapshot(self) -> RatingSnapshot:
        close = self.closes[-1]
        average_lengths = (10, 20, 30, 50, 100, 200) * 2 + (9, 20)
        average_scores = [
            -1 if _sma([*self.closes], length)[-1] > close else 1
            for length in average_lengths
        ]
        moving_average_rating = sum(average_scores) / 15.0

        oscillator_scores = [
            self._rsi_score(),
            self._stoch_score(self.closes, self.stoch_k),
            self._adx_score(),
            self._cci_score(),
            self._stoch_rsi_score(),
            self._awesome_score(),
            self._momentum_score(),
            self._macd_score(),
            self._wpr_score(),
            self._uo_score(),
            self._bbp_score(),
        ]
        oscillator_rating = sum(oscillator_scores) / 11.0
        rating = (moving_average_rating + oscillator_rating) / 2.0
        return RatingSnapshot(moving_average_rating, oscillator_rating, rating)

    def _rsi_series(self) -> list[float | None]:
        changes = [0.0] + [
            self.closes[index] - self.closes[index - 1]
            for index in range(1, len(self.closes))
        ]
        gains = _rma([max(change, 0.0) for change in changes], self.rsi_length)
        losses = _rma([max(-change, 0.0) for change in changes], self.rsi_length)
        result: list[float | None] = []
        for gain, loss in zip(gains, losses):
            if gain is None or loss is None:
                result.append(None)
            elif loss == 0:
                result.append(100.0)
            elif gain == 0:
                result.append(0.0)
            else:
                result.append(100.0 - 100.0 / (1.0 + gain / loss))
        return result

    def _rsi_score(self) -> int:
        current, previous = _last_pair(self._rsi_series())
        if current is None or previous is None:
            return 0
        if current > 70 and current < previous:
            return -1
        if current < 30 and current > previous:
            return 1
        return 0

    def _stoch_series(
        self,
        source: list[float],
        length: int,
        smooth_length: int,
        signal_length: int,
        highs: list[float] | None = None,
        lows: list[float] | None = None,
    ) -> tuple[list[float | None], list[float | None]]:
        high_values = self.highs if highs is None else highs
        low_values = self.lows if lows is None else lows
        raw: list[float | None] = [None] * len(source)
        for index in range(length - 1, len(source)):
            highest = max(high_values[index - length + 1 : index + 1])
            lowest = min(low_values[index - length + 1 : index + 1])
            spread = highest - lowest
            raw[index] = 0.0 if spread == 0 else 100.0 * (source[index] - lowest) / spread
        smooth = _sma(raw, smooth_length)
        return smooth, _sma(smooth, signal_length)

    def _stoch_score(self, source: list[float], length: int) -> int:
        k_values, d_values = self._stoch_series(
            source,
            length,
            self.stoch_smooth,
            self.stoch_d,
        )
        k_value, d_value = k_values[-1], d_values[-1]
        if k_value is None or d_value in (None, 0.0):
            return 0
        spread = (k_value / d_value - 1.0) * 100.0
        if k_value > 80 and spread < 0:
            return -1
        if k_value < 20 and spread > 0:
            return 1
        return 0

    def _cci_score(self) -> int:
        values: list[float | None] = [None] * len(self.closes)
        length = self.cci_length
        for index in range(length - 1, len(self.closes)):
            window = self.closes[index - length + 1 : index + 1]
            mean = sum(window) / length
            deviation = sum(abs(value - mean) for value in window) / length
            values[index] = 0.0 if deviation == 0 else (self.closes[index] - mean) / (0.015 * deviation)
        current, previous = _last_pair(values)
        if current is None or previous is None:
            return 0
        if current > 100 and current > previous:
            return -1
        if current < -100 and current < previous:
            return 1
        return 0

    def _awesome_score(self) -> int:
        midpoint = [(high + low) / 2.0 for high, low in zip(self.highs, self.lows)]
        fast = _sma([*midpoint], 5)
        slow = _sma([*midpoint], 34)
        values = [
            None if left is None or right is None else left - right
            for left, right in zip(fast, slow)
        ]
        current, previous = _last_pair(values)
        if current is None or previous is None:
            return 0
        if current > 0 and current > previous:
            return 1
        if current < 0 and current < previous:
            return -1
        return 0

    def _momentum_score(self) -> int:
        value = self.closes[-1] - self.closes[-1 - self.momentum_length]
        return 1 if value > 0 else -1

    def _macd_score(self) -> int:
        fast = _ema(self.closes, self.macd_fast)[-1]
        slow = _ema(self.closes, self.macd_slow)[-1]
        if fast is None or slow is None:
            return 0
        return 1 if fast - slow > 0 else -1

    def _stoch_rsi_score(self) -> int:
        rsi_values = self._rsi_series()
        finite_rsi = [0.0 if value is None else value for value in rsi_values]
        k_values, d_values = self._stoch_series(
            finite_rsi,
            self.stoch_k,
            self.stoch_d,
            self.stoch_smooth,
            finite_rsi,
            finite_rsi,
        )
        k_value, d_value = k_values[-1], d_values[-1]
        if k_value is None or d_value in (None, 0.0):
            return 0
        spread = (k_value / d_value - 1.0) * 100.0
        if k_value > 80 and spread < 0:
            return -1
        if k_value < 20 and spread > 0:
            return 1
        return 0

    def _wpr_score(self) -> int:
        values: list[float | None] = [None] * len(self.closes)
        length = self.wpr_length
        for index in range(length - 1, len(self.closes)):
            highest = max(self.highs[index - length + 1 : index + 1])
            lowest = min(self.lows[index - length + 1 : index + 1])
            spread = highest - lowest
            values[index] = 0.0 if spread == 0 else 100.0 * (self.closes[index] - highest) / spread
        current, previous = _last_pair(values)
        if current is None or previous is None:
            return 0
        if current < -80 and current > previous:
            return 1
        if current > -20 and current < previous:
            return -1
        return 0

    def _uo_score(self) -> int:
        bp: list[float] = []
        true_range: list[float] = []
        for index, close in enumerate(self.closes):
            previous_close = self.closes[index - 1] if index else close
            high = max(self.highs[index], previous_close)
            low = min(self.lows[index], previous_close)
            bp.append(close - low)
            true_range.append(high - low)
        averages: list[float] = []
        for length in self.uo_lengths:
            denominator = sum(true_range[-length:])
            averages.append(0.0 if denominator == 0 else sum(bp[-length:]) / denominator)
        value = 100.0 * (4.0 * averages[0] + 2.0 * averages[1] + averages[2]) / 7.0
        if value >= 70:
            return 1
        if value <= 30:
            return -1
        return 0

    def _adx_score(self) -> int:
        plus_dm = [0.0]
        minus_dm = [0.0]
        true_ranges = [self.highs[0] - self.lows[0]]
        for index in range(1, len(self.closes)):
            up = self.highs[index] - self.highs[index - 1]
            down = self.lows[index - 1] - self.lows[index]
            plus_dm.append(up if up > down and up > 0 else 0.0)
            minus_dm.append(down if down > up and down > 0 else 0.0)
            true_ranges.append(
                max(
                    self.highs[index] - self.lows[index],
                    abs(self.highs[index] - self.closes[index - 1]),
                    abs(self.lows[index] - self.closes[index - 1]),
                ),
            )
        tr_rma = _rma(true_ranges, self.di_length)
        plus_rma = _rma(plus_dm, self.di_length)
        minus_rma = _rma(minus_dm, self.di_length)
        plus: list[float | None] = []
        minus: list[float | None] = []
        for tr_value, plus_value, minus_value in zip(tr_rma, plus_rma, minus_rma):
            if tr_value in (None, 0.0) or plus_value is None or minus_value is None:
                plus.append(None)
                minus.append(None)
            else:
                plus.append(100.0 * plus_value / tr_value)
                minus.append(100.0 * minus_value / tr_value)
        dx = [
            0.0 if left is None or right is None or left + right == 0 else 100.0 * abs(left - right) / (left + right)
            for left, right in zip(plus, minus)
        ]
        adx_value = _rma(dx, self.adx_smoothing)[-1]
        plus_value, minus_value = plus[-1], minus[-1]
        if adx_value is None or plus_value is None or minus_value in (None, 0.0):
            return 0
        spread = (plus_value / minus_value - 1.0) * 100.0
        if adx_value >= 20 and spread > 0:
            return 1
        if adx_value >= 20 and spread < 0:
            return -1
        return 0

    def _bbp_score(self) -> int:
        ema_values = _ema(self.closes, self.bbp_ema_length)
        if len(ema_values) < 2 or ema_values[-1] is None or ema_values[-2] is None:
            return 0
        bulls = [
            None if ema is None else high - ema
            for high, ema in zip(self.highs, ema_values)
        ]
        bears = [
            None if ema is None else low - ema
            for low, ema in zip(self.lows, ema_values)
        ]
        current_bull, previous_bull = _last_pair(bulls)
        current_bear, previous_bear = _last_pair(bears)
        score = 0
        if current_bear is not None and previous_bear is not None and current_bear < 0 and current_bear > previous_bear:
            score = 1
        if current_bull is not None and previous_bull is not None and current_bull > 0 and current_bull < previous_bull:
            score = -1
        return score


STRATEGY_SLUG = "moving-average-crossover-rating"


class MovingAverageCrossoverRatingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    stoch_k: PositiveInt = 14
    stoch_d: PositiveInt = 3
    stoch_smooth: PositiveInt = 3
    cci_length: PositiveInt = 20
    momentum_length: PositiveInt = 10
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 27
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    bbp_ema_length: PositiveInt = 13
    wpr_length: PositiveInt = 14
    uo_length_1: PositiveInt = 7
    uo_length_2: PositiveInt = 14
    uo_length_3: PositiveInt = 28
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 500.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.15013
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.21


class MovingAverageCrossoverRatingStrategy(Strategy):
    """Reverse between long and short from the FMZ composite rating.

    The legacy fixed trade size is replaced by the shared capital-fraction sizing.

    Managed runtime contract (Strategy Refactor V3): openings are sized by the shared
    capital-fraction decision with the Runtime exposure snapshot. A reversal closes the
    opposite position reduce-only first and opens only once flat with nothing pending.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches until flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: MovingAverageCrossoverRatingStrategyConfig) -> None:
        super().__init__(config)
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if not config.uo_length_1 < config.uo_length_2 < config.uo_length_3:
            raise ValueError("Ultimate oscillator lengths must be strictly increasing")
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
        self._model = RatingSignalModel(
            rsi_length=int(config.rsi_length),
            stoch_k=int(config.stoch_k),
            stoch_d=int(config.stoch_d),
            stoch_smooth=int(config.stoch_smooth),
            cci_length=int(config.cci_length),
            momentum_length=int(config.momentum_length),
            macd_fast=int(config.macd_fast),
            macd_slow=int(config.macd_slow),
            adx_smoothing=int(config.adx_smoothing),
            di_length=int(config.di_length),
            bbp_ema_length=int(config.bbp_ema_length),
            wpr_length=int(config.wpr_length),
            uo_length_1=int(config.uo_length_1),
            uo_length_2=int(config.uo_length_2),
            uo_length_3=int(config.uo_length_3),
        )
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
            self._update_model(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        direction = self._update_signal(bar)
        if self._risk_exit(bar):
            return
        if direction is None or self._has_pending():
            return
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        self._reverse_to(side, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> str | None:
        """Update the rating model and return ``LONG``, ``SHORT`` or no action."""
        snapshot = self._update_model(bar)
        if snapshot is None or not isfinite(snapshot.rating):
            return None
        direction = _rating_direction(snapshot.rating)
        if direction > 0:
            return "LONG"
        if direction < 0:
            return "SHORT"
        return None

    def _update_model(self, bar: Bar) -> RatingSnapshot | None:
        return self._model.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._model = RatingSignalModel(
            rsi_length=int(self.config.rsi_length),
            stoch_k=int(self.config.stoch_k),
            stoch_d=int(self.config.stoch_d),
            stoch_smooth=int(self.config.stoch_smooth),
            cci_length=int(self.config.cci_length),
            momentum_length=int(self.config.momentum_length),
            macd_fast=int(self.config.macd_fast),
            macd_slow=int(self.config.macd_slow),
            adx_smoothing=int(self.config.adx_smoothing),
            di_length=int(self.config.di_length),
            bbp_ema_length=int(self.config.bbp_ema_length),
            wpr_length=int(self.config.wpr_length),
            uo_length_1=int(self.config.uo_length_1),
            uo_length_2=int(self.config.uo_length_2),
            uo_length_3=int(self.config.uo_length_3),
        )
        self._exit_pending = False
        self._deferred_entry = None
