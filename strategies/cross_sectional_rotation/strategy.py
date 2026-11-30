from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log
from statistics import pstdev

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class CrossSectionalRotationConfig(StrategyConfig, frozen=True):
    """Bar-only cross-sectional momentum rotation configuration."""

    instrument_ids: tuple[InstrumentId, ...]
    bar_types: tuple[BarType, ...]
    momentum_bars: PositiveInt = 168
    rebalance_bars: PositiveInt = 168
    top_n: PositiveInt = 1
    volatility_adjusted: bool = True
    require_positive_momentum: bool = True
    allow_short: bool = True
    notional_fraction: PositiveFloat = 0.8
    warmup_days: PositiveInt = 10


class CrossSectionalRotation(Strategy):
    """Rotate into the strongest and weakest assets by trailing return.

    The ranking is calculated only after synchronized completed bars. With shorts
    enabled, the strongest asset is bought and the weakest is sold short using
    equal notional legs.
    """

    def __init__(self, config: CrossSectionalRotationConfig) -> None:
        super().__init__(config)
        if len(config.instrument_ids) != len(config.bar_types) or len(config.instrument_ids) < 2:
            raise ValueError("instrument_ids and bar_types must contain at least two matching markets")
        if config.top_n > len(config.instrument_ids):
            raise ValueError("top_n cannot exceed the number of markets")
        self.instruments: list[Instrument | None] = [None] * len(config.instrument_ids)
        self._closes = [deque(maxlen=config.momentum_bars + 2) for _ in config.instrument_ids]
        self._pending: dict[int, dict[int, float]] = {}
        self._bars_since_rebalance = config.rebalance_bars

    def on_start(self) -> None:
        self.instruments = [self.cache.instrument(item) for item in self.config.instrument_ids]
        if any(item is None for item in self.instruments):
            self.log.error("One or more rotation markets are unavailable")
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
        index = next((i for i, item in enumerate(self.config.bar_types) if item == bar.bar_type), None)
        if index is None:
            return
        pending = self._pending.setdefault(int(bar.ts_event), {})
        pending[index] = bar.close.as_double()
        if len(pending) != len(self._closes):
            return
        values = [pending[i] for i in range(len(self._closes))]
        self._pending.pop(int(bar.ts_event), None)
        for i, value in enumerate(values):
            self._closes[i].append(value)
        if evaluate:
            self._evaluate()

    def _evaluate(self) -> None:
        if any(len(item) < self.config.momentum_bars + 1 for item in self._closes):
            return
        self._bars_since_rebalance += 1
        if self._bars_since_rebalance < self.config.rebalance_bars:
            return
        if any(
            self.cache.orders_open(instrument_id=item, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=item, strategy_id=self.id)
            for item in self.config.instrument_ids
        ):
            return
        raw_momentum = [log(series[-1] / series[-self.config.momentum_bars - 1]) for series in self._closes]
        if self.config.volatility_adjusted:
            scores = []
            volatilities = []
            for series, momentum in zip(self._closes, raw_momentum):
                returns = [log(series[i] / series[i - 1]) for i in range(1, len(series))]
                volatility = pstdev(returns[-self.config.momentum_bars:])
                volatilities.append(volatility)
                scores.append(momentum / volatility if volatility > 1e-12 else 0.0)
        else:
            scores = raw_momentum
            volatilities = []
            for series in self._closes:
                returns = [log(series[i] / series[i - 1]) for i in range(1, len(series))]
                volatilities.append(pstdev(returns[-self.config.momentum_bars:]))
        ranking = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        target: dict[int, OrderSide] = {}
        if self.config.allow_short:
            target[ranking[0]] = OrderSide.BUY
            target[ranking[-1]] = OrderSide.SELL
        elif not self.config.require_positive_momentum or max(raw_momentum) > 0.0:
            for i in ranking[: self.config.top_n]:
                target[i] = OrderSide.BUY
        current: dict[int, OrderSide] = {}
        for i, instrument_id in enumerate(self.config.instrument_ids):
            if self.portfolio.is_net_long(instrument_id):
                current[i] = OrderSide.BUY
            elif self.portfolio.is_net_short(instrument_id):
                current[i] = OrderSide.SELL
        if current and (any(current.get(i) != side for i, side in target.items()) or any(i not in target for i in current)):
            for i in current:
                self.close_all_positions(self.config.instrument_ids[i], reduce_only=True)
            self._bars_since_rebalance = 0
            return
        if current == target:
            self._bars_since_rebalance = 0
            return
        for i, side in target.items():
            self._enter(i, side, target)
        self._bars_since_rebalance = 0

    def _enter(self, index: int, side: OrderSide, target: dict[int, OrderSide]) -> None:
        instrument = self.instruments[index]
        if instrument is None:
            return
        account = self.cache.account_for_venue(instrument.id.venue)
        if account is None:
            return
        balance = account.balance_total(instrument.settlement_currency)
        if balance is None:
            return
        weight = 1.0 / len(target)
        raw_qty = balance.as_double() * float(self.config.notional_fraction) * weight
        raw_qty /= self._closes[index][-1] * float(instrument.multiplier)
        try:
            quantity = instrument.make_qty(raw_qty, round_down=True)
        except ValueError:
            return
        self.submit_order(self.order_factory.market(
            instrument_id=instrument.id,
            order_side=side,
            quantity=quantity,
        ))

    def on_stop(self) -> None:
        for instrument_id in self.config.instrument_ids:
            self.cancel_all_orders(instrument_id)
            self.close_all_positions(instrument_id, reduce_only=True)
            self.unsubscribe_bars(self.config.bar_types[self.config.instrument_ids.index(instrument_id)])
