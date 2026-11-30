from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def select_risk_balanced_targets(
    histories: list[deque[float]],
    *,
    momentum_bars: int,
    top_n: int,
    minimum_score_spread: float,
    allow_short: bool,
) -> dict[int, float]:
    """Return signed target weights from synchronized close-price histories.

    Scores are trailing log returns divided by their realized volatility.  A
    minimum best-versus-worst score spread prevents rotation in an
    indistinguishable cross-section.  Long and short legs are each normalized
    independently by inverse volatility, giving both sides equal gross weight.
    """
    if len(histories) < 2 or top_n < 1 or (allow_short and 2 * top_n > len(histories)):
        raise ValueError("top_n is incompatible with the configured market count")
    if any(len(series) < momentum_bars + 1 for series in histories):
        return {}

    scores: list[tuple[int, float, float]] = []
    for index, series in enumerate(histories):
        values = list(series)[-momentum_bars - 1 :]
        returns = [log(values[offset] / values[offset - 1]) for offset in range(1, len(values))]
        volatility = pstdev(returns)
        if volatility <= 1e-12:
            continue
        scores.append((index, log(values[-1] / values[0]) / volatility, volatility))
    if len(scores) < (2 * top_n if allow_short else top_n):
        return {}

    ranking = sorted(scores, key=lambda item: item[1], reverse=True)
    if allow_short and ranking[0][1] - ranking[-1][1] < minimum_score_spread:
        return {}
    longs = ranking[:top_n]
    shorts = ranking[-top_n:] if allow_short else []
    if not allow_short and longs[0][1] <= 0.0:
        return {}

    def normalized(items: list[tuple[int, float, float]], gross: float) -> dict[int, float]:
        total = sum(1.0 / item[2] for item in items)
        return {index: gross * (1.0 / volatility) / total for index, _score, volatility in items}

    targets = normalized(longs, 0.5 if allow_short else 1.0)
    for index, weight in normalized(shorts, 0.5).items():
        targets[index] = -weight
    return targets


class RiskAdjustedCrossSectionalMomentumConfig(StrategyConfig, frozen=True):
    """Configuration for market-neutral, volatility-balanced momentum rotation."""

    instrument_ids: tuple[InstrumentId, ...]
    bar_types: tuple[BarType, ...]
    momentum_bars: PositiveInt = 168
    rebalance_bars: PositiveInt = 24
    top_n: PositiveInt = 2
    minimum_score_spread: PositiveFloat = 0.75
    allow_short: bool = True
    notional_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 14


class RiskAdjustedCrossSectionalMomentum(Strategy):
    """Market-neutral cross-sectional momentum with volatility-balanced legs.

    This is an AlgoRover-native successor to the repository's experimental
    ``xs_momentum`` scripts.  It requires synchronized completed bars, ranks a
    fixed preset universe by volatility-adjusted trailing return, and rotates
    into the strongest and weakest baskets only when their score dispersion is
    sufficiently large.  Rebalances are two-phase: obsolete positions are
    closed first, then the exact saved target is entered after fills complete.
    """

    def __init__(self, config: RiskAdjustedCrossSectionalMomentumConfig) -> None:
        super().__init__(config)
        if len(config.instrument_ids) != len(config.bar_types) or len(config.instrument_ids) < 2:
            raise ValueError("instrument_ids and bar_types must contain matching markets")
        if config.allow_short and 2 * config.top_n > len(config.instrument_ids):
            raise ValueError("top_n requires at least two long and two short baskets")
        if not config.allow_short and config.top_n > len(config.instrument_ids):
            raise ValueError("top_n cannot exceed the number of markets")
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instruments: list[Instrument | None] = [None] * len(config.instrument_ids)
        self._closes = [deque(maxlen=config.momentum_bars + 1) for _ in config.instrument_ids]
        self._pending_bars: dict[int, dict[int, float]] = {}
        self._bars_since_rebalance = config.rebalance_bars
        self._pending_target: dict[int, float] | None = None

    def on_start(self) -> None:
        self.instruments = [self.cache.instrument(instrument_id) for instrument_id in self.config.instrument_ids]
        if any(instrument is None for instrument in self.instruments):
            self.log.error("One or more cross-sectional markets are unavailable")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in self.config.bar_types:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._ingest(data, evaluate=False)

    def on_bar(self, bar: Bar) -> None:
        self._ingest(bar, evaluate=True)

    def _ingest(self, bar: Bar, *, evaluate: bool) -> None:
        index = next((item for item, bar_type in enumerate(self.config.bar_types) if bar_type == bar.bar_type), None)
        if index is None:
            return
        pending = self._pending_bars.setdefault(int(bar.ts_event), {})
        pending[index] = bar.close.as_double()
        if len(pending) != len(self._closes):
            return
        values = [pending[item] for item in range(len(self._closes))]
        self._pending_bars.pop(int(bar.ts_event), None)
        for item, value in enumerate(values):
            self._closes[item].append(value)
        if evaluate:
            self._evaluate()

    def _has_working_orders(self) -> bool:
        return any(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
            for instrument_id in self.config.instrument_ids
        )

    def _current_sides(self) -> dict[int, int]:
        sides: dict[int, int] = {}
        for index, instrument_id in enumerate(self.config.instrument_ids):
            if self.portfolio.is_net_long(instrument_id):
                sides[index] = 1
            elif self.portfolio.is_net_short(instrument_id):
                sides[index] = -1
        return sides

    def _evaluate(self) -> None:
        if any(len(series) < self.config.momentum_bars + 1 for series in self._closes):
            return
        if self._has_working_orders():
            return
        current = self._current_sides()
        if self._pending_target is not None:
            if current:
                return
            target, self._pending_target = self._pending_target, None
            self._enter_target(target)
            return

        self._bars_since_rebalance += 1
        if self._bars_since_rebalance < self.config.rebalance_bars:
            return
        target = select_risk_balanced_targets(
            self._closes,
            momentum_bars=self.config.momentum_bars,
            top_n=self.config.top_n,
            minimum_score_spread=float(self.config.minimum_score_spread),
            allow_short=self.config.allow_short,
        )
        target_sides = {index: 1 if weight > 0 else -1 for index, weight in target.items()}
        self._bars_since_rebalance = 0
        if current == target_sides:
            return
        self._pending_target = target
        if current:
            for index in current:
                self.close_all_positions(self.config.instrument_ids[index], reduce_only=True)
            return
        self._pending_target = None
        self._enter_target(target)

    def _enter_target(self, target: dict[int, float]) -> None:
        for index, weight in target.items():
            instrument = self.instruments[index]
            if instrument is None:
                continue
            account = self.cache.account_for_venue(instrument.id.venue)
            balance = account.balance_total(instrument.settlement_currency) if account else None
            if balance is None:
                continue
            raw_quantity = balance.as_double() * float(self.config.notional_fraction) * abs(weight)
            raw_quantity /= self._closes[index][-1] * float(instrument.multiplier)
            try:
                quantity = instrument.make_qty(raw_quantity, round_down=True)
            except ValueError:
                continue
            self.submit_order(self.order_factory.market(
                instrument_id=instrument.id,
                order_side=OrderSide.BUY if weight > 0 else OrderSide.SELL,
                quantity=quantity,
            ))

    def on_stop(self) -> None:
        for index, instrument_id in enumerate(self.config.instrument_ids):
            self.cancel_all_orders(instrument_id)
            self.close_all_positions(instrument_id, reduce_only=True)
            self.unsubscribe_bars(self.config.bar_types[index])
