from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-cycle-sentiment-bracket"


FIB_PERIODS = (1, 2, 3, 5, 8, 13, 21, 34, 55, 89)
FIB_WEIGHTS = (1.158, 1.119, 1.153, 1.272, 1.295, 1.523, 1.588, 2.1, 1.816, 2.832)


@dataclass
class _CycleState:
    highs: deque[float]
    lows: deque[float]
    ohlc4s: deque[float]
    prev_aa: float = 0.0
    prev_ra: float = 0.0


class MultiCycleSentimentBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 53.0
    stop_loss_pct: PositiveFloat = 7.0
    long_level: PositiveFloat = 0.70
    short_level: PositiveFloat = 0.68
    peak_lookback: PositiveInt = 89
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiCycleSentimentBracket(Strategy):
    """Multi-cycle weighted sentiment with delta peaks and TP/SL brackets.

    FMZ index 3407 (Sentiment-Based-XBT-Futures-Trading-Strategy.md). Synthetic
    sentiment from Fibonacci-window place×range weights (bar-only, not external
    funding/OI). Long when deltashort peaks; short when deltalong peaks; after
    sentiment zero-cross and warmup. TP/SL from entry with stoptrade gate. Review
    2026-08-14: peakfindlong uses highest(deltalong); peakfindshort uses
    highest(deltashort). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Managed ``order_fraction`` sizing replaces the source leverage quantity.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The source percent stop is anchored
    at the actual average fill (``avg_px_open``) and checked on completed-bar closes; the
    stop, the take-profit and a net position without a strategy position record cancel
    open orders and close reduce-only, latched until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    avg_px_open stop anchor and exit latch.
    """

    def __init__(self, config: MultiCycleSentimentBracketConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._cycles = [
            _CycleState(highs=deque(maxlen=p), lows=deque(maxlen=p), ohlc4s=deque(maxlen=p))
            for p in FIB_PERIODS
        ]
        self._bar_count: int = 0
        self._prev_sentiment: float | None = None
        self._deltalong: float = 0.0
        self._deltashort: float = 0.0
        self._deltalong_hist: deque[float] = deque(maxlen=int(config.peak_lookback))
        self._deltashort_hist: deque[float] = deque(maxlen=int(config.peak_lookback))
        self._o_flag: int = 0
        self._stoptrade: int = 0
        self._longstart: float = 0.0
        self._shortstart: float = 0.0
        self._highsincelong: float = 0.0
        self._lowsinceshort: float = 1_000_000.0
        self._had_long: bool = False
        self._had_short: bool = False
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        sig = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if sig is None or self._has_pending():
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        if is_long and not self._had_long:
            self._longstart = close
            self._highsincelong = max(high, self._highsincelong)
            self._had_long = True
        elif is_long:
            self._highsincelong = max(self._highsincelong, high, bar.high.as_double())
        elif not is_long:
            self._had_long = False
            self._highsincelong = 0.0

        if is_short and not self._had_short:
            self._shortstart = close
            self._lowsinceshort = min(low, self._lowsinceshort)
            self._had_short = True
        elif is_short:
            self._lowsinceshort = min(self._lowsinceshort, low)
        elif not is_short:
            self._had_short = False
            self._lowsinceshort = 1_000_000.0

        closelong = (
            is_long
            and self._longstart > 0.0
            and ((self._highsincelong / self._longstart - 1.0) * 100.0)
            > float(self.config.take_profit_pct)
        )
        closeshort = (
            is_short
            and self._shortstart > 0.0
            and self._lowsinceshort < 1_000_000.0
            and ((self._shortstart / self._lowsinceshort - 1.0) * 100.0)
            > float(self.config.take_profit_pct)
        )
        stop_hit = in_position and self._stop_hit(close, is_long=is_long)

        if closelong:
            self._stoptrade = 1
        if closeshort:
            self._stoptrade = -1

        raw_long = sig["long"]
        raw_short = sig["short"]

        if raw_short and self._stoptrade == 1:
            self._stoptrade = 0
        if raw_long and self._stoptrade == -1:
            self._stoptrade = 0

        if closelong or closeshort or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        long_sig = raw_long and self._stoptrade == 0
        short_sig = raw_short and self._stoptrade == 0

        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _stop_hit(self, close: float, *, is_long: bool) -> bool:
        position = self._strategy_position()
        if position is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return close * 100.0 <= entry * (100.0 - pct)
        return close * (100.0 - pct) >= entry * 100.0

    def _clear_exit_state(self) -> None:
        pass

    def _advance(self, bar: Bar) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        ohlc4 = (open_ + high + low + close) / 4.0

        self._bar_count += 1
        places: list[float] = []
        ranges: list[float] = []

        for cycle, period in zip(self._cycles, FIB_PERIODS, strict=True):
            cycle.highs.append(high)
            cycle.lows.append(low)
            cycle.ohlc4s.append(ohlc4)
            if len(cycle.highs) < period:
                places.append(0.0)
                ranges.append(0.0)
                continue
            ra = max(cycle.highs) - min(cycle.lows)
            aa = sum(cycle.ohlc4s) / len(cycle.ohlc4s)
            ha = cycle.prev_aa + cycle.prev_ra / 2.0
            la = cycle.prev_aa - cycle.prev_ra / 2.0
            span = ha - la
            if span != 0.0:
                place = ((close - la) / span - 0.5) * -100.0
            else:
                place = 0.0
            places.append(place)
            ranges.append(ra)
            cycle.prev_aa = aa
            cycle.prev_ra = ra

        if self._bar_count <= max(FIB_PERIODS):
            return None

        weight_sum = sum(FIB_WEIGHTS)
        numer = 0.0
        divisors = list(reversed(FIB_PERIODS))
        for place, rng, divisor, weight in zip(places, ranges, divisors, FIB_WEIGHTS, strict=True):
            numer += (place / divisor) * rng * weight
        sentiment = numer / weight_sum if weight_sum else 0.0

        prev_sent = self._prev_sentiment
        if prev_sent is not None:
            if sentiment > 0.0:
                self._deltalong += sentiment - prev_sent
            else:
                self._deltalong = 0.0
            if sentiment < 0.0:
                self._deltashort += (sentiment - prev_sent) * -1.0
            else:
                self._deltashort = 0.0

        self._deltalong_hist.append(self._deltalong)
        self._deltashort_hist.append(self._deltashort)

        if prev_sent is not None:
            crossed_zero = (prev_sent <= 0.0 < sentiment) or (prev_sent >= 0.0 > sentiment)
            if crossed_zero and self._bar_count > int(self.config.peak_lookback):
                self._o_flag = 1

        self._prev_sentiment = sentiment

        peak_long = (
            max(self._deltalong_hist) * float(self.config.long_level)
            if self._deltalong_hist
            else 0.0
        )
        peak_short = (
            max(self._deltashort_hist) * float(self.config.short_level)
            if self._deltashort_hist
            else 0.0
        )

        long_sig = self._deltashort > peak_long and self._o_flag == 1
        short_sig = self._deltalong > peak_short and self._o_flag == 1

        return {"sentiment": sentiment, "long": long_sig, "short": short_sig}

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
        self._clear_exit_state()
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _strategy_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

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
        for cycle in self._cycles:
            cycle.highs.clear()
            cycle.lows.clear()
            cycle.ohlc4s.clear()
            cycle.prev_aa = 0.0
            cycle.prev_ra = 0.0
        self._bar_count = 0
        self._prev_sentiment = None
        self._deltalong = 0.0
        self._deltashort = 0.0
        self._deltalong_hist.clear()
        self._deltashort_hist.clear()
        self._o_flag = 0
        self._stoptrade = 0
        self._exit_pending = False
        self._deferred_entry = None
