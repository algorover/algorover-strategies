from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-rsi-cci-dca-long"


def stop_loss_hit(side: int, low: float, high: float, average_entry: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar touched the percent stop from the actual average entry."""
    if side > 0:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side < 0:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _cci(typical: float, window: deque[float]) -> float | None:
    if len(window) < 2:
        return None
    seq = list(window)
    mean = sum(seq) / len(seq)
    dev = sum(abs(x - mean) for x in seq) / len(seq)
    if dev == 0.0:
        return 0.0
    return (typical - mean) / (0.015 * dev)


@dataclass
class _RsiVote:
    enabled: bool
    long_below: float
    rsi: RelativeStrengthIndex


@dataclass
class _CciVote:
    enabled: bool
    long_below: float
    window: deque[float]
    length: int


class MtfRsiCciDcaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    mid_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    slow_bar_spec: str = "30-MINUTE-LAST-EXTERNAL"
    take_profit_pct: PositiveFloat = 0.014
    dca_step_pct: PositiveFloat = 0.20
    order_weight_1: PositiveFloat = 0.1303
    order_weight_2: PositiveFloat = 0.1429
    order_weight_3: PositiveFloat = 0.1719
    order_weight_4: PositiveFloat = 0.2267
    order_weight_5: PositiveFloat = 0.3280
    stop_loss_pct: PositiveFloat = 70.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.03909
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfRsiCciDcaLong(Strategy):
    """Multi-timeframe RSI/CCI consensus DCA long with percent take-profit.

    FMZ index 4051 (Multi-timeframe-RSICCIBollinger-Band-DCA-Strategy.md). Long-bot
    only: all six RSI/CCI feeds must agree before staged adds.     Pine limit grid at
    20% steps approximated with market adds when price reaches each DCA level while
    the consensus signal holds. Source ``period: 1d`` header; indicator feeds
    5m/15m/30m on ``15-MINUTE-LAST-EXTERNAL`` evaluation bar.
    2026-08-18: fix mid (15m) feed update on signal bar (was skipped in on_bar).

    Changelog 2026-09-26: Strategy Refactor V3. The five source DCA weights are
    scalar parameters; every layer is sized separately by the shared managed
    capital-fraction decision with the Runtime exposure snapshot.
    ``order_fraction`` is the first layer (legacy notional_fraction 0.30 x
    weight 1) and later layers use ``weight_k / weight_1`` as the bounded
    strategy size multiplier; layers submitted on the same bar are added to the
    reserved exposure. An added ``stop_loss_pct`` stop from the actual average
    entry (beyond the deepest default layer), the take-profit, and a position
    without an average entry cancel open orders and latch reduce-only closes
    until flat.
    """

    def __init__(self, config: MtfRsiCciDcaLongConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        weights = self._weights(config)
        if config.order_fraction * sum(w / weights[0] for w in weights) > config.max_total_exposure_fraction:
            raise ValueError("DCA layers exceed the exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast_bar_type = _derive_bar_type(config.instrument_id, config.fast_bar_spec)
        self.mid_bar_type = _derive_bar_type(config.instrument_id, config.mid_bar_spec)
        self.slow_bar_type = _derive_bar_type(config.instrument_id, config.slow_bar_spec)
        self._bar_types = (self.fast_bar_type, self.mid_bar_type, self.slow_bar_type)
        self._rsi_votes = [
            _RsiVote(True, 65.0, RelativeStrengthIndex(14, ma_type=MovingAverageType.WILDER)),
            _RsiVote(True, 72.0, RelativeStrengthIndex(14, ma_type=MovingAverageType.WILDER)),
            _RsiVote(True, 74.0, RelativeStrengthIndex(14, ma_type=MovingAverageType.WILDER)),
        ]
        self._cci_votes = [
            _CciVote(True, 190.0, deque(maxlen=20), 20),
            _CciVote(True, 195.0, deque(maxlen=20), 20),
            _CciVote(True, 200.0, deque(maxlen=20), 20),
        ]
        self._anchor_price = 0.0
        self._filled_levels = 0
        self._exit_pending = False

    @staticmethod
    def _weights(config) -> tuple[float, float, float, float, float]:
        return (
            float(config.order_weight_1),
            float(config.order_weight_2),
            float(config.order_weight_3),
            float(config.order_weight_4),
            float(config.order_weight_5),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in self._bar_types:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._update_feed(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type in self._bar_types:
            self._update_feed(bar)
            if bar.bar_type != self.signal_bar_type:
                return
        elif bar.bar_type != self.signal_bar_type:
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        exit_now = False
        if in_position:
            avg_px = self._average_entry()
            exit_now = (
                avg_px is None
                or stop_loss_hit(
                    1, bar.low.as_double(), bar.high.as_double(), avg_px,
                    float(self.config.stop_loss_pct),
                )
                or close >= avg_px * (1.0 + float(self.config.take_profit_pct))
            )
        if exit_now or self._exit_pending:
            self._filled_levels = 0
            self._anchor_price = 0.0
            if self._latch_exit(in_position) or exit_now:
                return
            is_long = False

        buy_ok = self._buy_ok()
        if not buy_ok or self._has_pending():
            return

        if not is_long:
            self._anchor_price = close
            self._add_level(0, close)
            self._filled_levels = 1
            return

        step = float(self.config.dca_step_pct)
        submitted: list[tuple[str, float]] = []
        while self._filled_levels < len(self._weights(self.config)):
            target = self._anchor_price * (1.0 - step * self._filled_levels)
            if close > target:
                break
            self._add_level(self._filled_levels, close, submitted)
            self._filled_levels += 1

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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _update_feed(self, bar: Bar) -> None:
        idx = self._feed_index(bar.bar_type)
        if idx is None:
            return
        typical = (bar.high.as_double() + bar.low.as_double() + bar.close.as_double()) / 3.0
        close = bar.close.as_double()
        self._rsi_votes[idx].rsi.update_raw(close)
        cci_vote = self._cci_votes[idx]
        cci_vote.window.append(typical)

    def _feed_index(self, bar_type: BarType) -> int | None:
        if bar_type == self.fast_bar_type:
            return 0
        if bar_type == self.mid_bar_type:
            return 1
        if bar_type == self.slow_bar_type:
            return 2
        return None

    def _buy_ok(self) -> bool:
        for vote in self._rsi_votes:
            if not vote.enabled or not vote.rsi.initialized:
                return False
            if float(vote.rsi.value) * 100.0 >= vote.long_below:
                return False
        for vote in self._cci_votes:
            if not vote.enabled or len(vote.window) < vote.length:
                return False
            cci_val = _cci(vote.window[-1], vote.window)
            if cci_val is None or cci_val >= vote.long_below:
                return False
        return True

    def _add_level(
        self,
        level: int,
        price: float,
        submitted: list[tuple[str, float]] | None = None,
    ) -> None:
        """Submit one DCA layer; same-bar layers are counted as reserved exposure."""
        if level >= len(self._weights(self.config)):
            return
        prior = tuple(submitted or ())
        qty = self._qty(price, level, prior)
        if qty is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=qty,
        )
        self.submit_order(order)
        if submitted is not None:
            notional = float(qty) * price * float(self.instrument.multiplier)
            submitted.append((str(order.client_order_id), notional))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, level: int = 0, prior_legs: tuple[tuple[str, float], ...] = ()):
        """Size one layer from the Runtime snapshot; never assume flat or read balance.

        ``prior_legs`` are layers already submitted on this bar: they are excluded
        from the snapshot and added to the reserved exposure explicitly.
        """
        try:
            excluded = {"exclude_order_ids": tuple(key for key, _ in prior_legs)} if prior_legs else {}
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
                **excluded,
            )
            reserved = snapshot.reserved_open_order_exposure + sum(n for _, n in prior_legs)
            c = self.config
            multiplier = 1.0
            if level > 0:
                weights = self._weights(c)
                multiplier = weights[level] / weights[0]
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                strategy_size_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
                "dca_level": level,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in self._bar_types:
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        for vote in self._rsi_votes:
            vote.rsi.reset()
        for vote in self._cci_votes:
            vote.window.clear()
        self._anchor_price = 0.0
        self._filled_levels = 0
        self._exit_pending = False
