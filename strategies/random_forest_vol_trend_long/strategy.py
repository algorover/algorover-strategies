from __future__ import annotations

from collections import Counter, deque
from datetime import timedelta

import numpy as np

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _classify_volt(volt: float, threshold: float) -> int:
    if threshold > volt > -threshold:
        return 0
    if volt >= threshold:
        return 1
    return -1


def _bootstrap_predict(
    train_x: list[tuple[int, ...]],
    train_y: list[int],
    query: tuple[int, ...],
    *,
    n_trees: int = 100,
    seed: int = 0,
) -> int:
    if not train_x:
        return 0
    rng = np.random.default_rng(seed)
    votes: list[int] = []
    for _ in range(n_trees):
        idx = rng.integers(0, len(train_x), len(train_x))
        bx = [train_x[i] for i in idx]
        by = [train_y[i] for i in idx]
        matched = [by[j] for j in range(len(bx)) if list(bx[j]) == list(query)]
        if matched:
            votes.append(Counter(matched).most_common(1)[0][0])
        else:
            votes.append(Counter(by).most_common(1)[0][0])
    return Counter(votes).most_common(1)[0][0]


STRATEGY_SLUG = "random-forest-vol-trend-long"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class RandomForestVolTrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    win_len: PositiveInt = 8
    volt_threshold: PositiveFloat = 0.005
    min_train_samples: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class RandomForestVolTrendLong(Strategy):
    """Long-only hourly volatility-pattern random forest trend model.

    FMZ index 3697 (基于随机森林的趋势策略.md). Executable FMZ Python samples hourly
    prices, labels 0.5% volatility moves, trains on 200 pattern windows, and buys when
    the forest predicts uptrend (+1) and sells on downtrend (-1). Ported to 1h bars;
    ``sklearn.ensemble.RandomForestClassifier`` replaced by bootstrap majority vote on
    discrete trend tuples (same training labels). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    ``notional_fraction`` balance allocation); one netting position, no adds. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending; it is
    restart-safe because it reads ``avg_px_open`` from the cache.
    """

    def __init__(self, config: RandomForestVolTrendLongConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        maxlen = int(config.win_len) + 2
        self._recent_prices: deque[float] = deque(maxlen=maxlen)
        self._train_x: deque[tuple[int, ...]] = deque(maxlen=300)
        self._train_y: deque[int] = deque(maxlen=300)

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
        prediction = self._advance(bar, trade=True)
        close = bar.close.as_double()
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
        if prediction is None or self._has_pending():
            return
        if not in_position and prediction == 1:
            self._enter(OrderSide.BUY, close)
        elif is_long and prediction == -1:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        self._recent_prices.append(close)
        maxlen = self._recent_prices.maxlen
        if maxlen is None or len(self._recent_prices) < maxlen:
            return None

        prices = list(self._recent_prices)
        price_list = prices[:maxlen - 1]
        volts = [prices[i + 1] / price_list[i] - 1.0 for i in range(len(price_list))]
        threshold = float(self.config.volt_threshold)
        trend_list = [_classify_volt(v, threshold) for v in volts]
        self._train_x.append(tuple(trend_list[:-1]))
        self._train_y.append(trend_list[-1])

        min_train = int(self.config.min_train_samples)
        if len(self._train_x) < min_train:
            return None

        query = tuple(trend_list[1:])
        prediction = _bootstrap_predict(
            list(self._train_x),
            list(self._train_y),
            query,
        )
        return prediction

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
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
        self._exit_pending = False
        self._recent_prices.clear()
        self._train_x.clear()
        self._train_y.clear()
