from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-rsi-stoch-avg-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


@dataclass
class _TfOsc:
    bar_type: BarType
    rsi: RelativeStrengthIndex
    k_period: int
    k_smooth: int
    highs: deque[float]
    lows: deque[float]
    closes: deque[float]
    k_raw: deque[float]
    rsi_value: float | None = None
    stoch_value: float | None = None

    def update(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)
        self.rsi.update_raw(close)
        if self.rsi.initialized:
            self.rsi_value = float(self.rsi.value) * 100.0
        if len(self.closes) < self.k_period:
            return
        window_high = max(list(self.highs)[-self.k_period :])
        window_low = min(list(self.lows)[-self.k_period :])
        if window_high <= window_low:
            raw_k = 50.0
        else:
            raw_k = 100.0 * (close - window_low) / (window_high - window_low)
        self.k_raw.append(raw_k)
        if len(self.k_raw) >= self.k_smooth:
            self.stoch_value = sum(list(self.k_raw)[-self.k_smooth :]) / self.k_smooth


class MtfRsiStochAvgFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tf1_spec: str = "1-WEEK-LAST-EXTERNAL"
    tf2_spec: str = "1-DAY-LAST-EXTERNAL"
    tf3_spec: str = "4-HOUR-LAST-EXTERNAL"
    tf4_spec: str = "1-HOUR-LAST-EXTERNAL"
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    stoch_smooth: PositiveInt = 3
    rsi_oversold: PositiveFloat = 30.0
    rsi_overbought: PositiveFloat = 70.0
    stoch_oversold: PositiveFloat = 30.0
    stoch_overbought: PositiveFloat = 70.0
    stoch_exit_high: PositiveFloat = 70.0
    stoch_exit_low: PositiveFloat = 30.0
    rsi_exit_mid: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfRsiStochAvgFlip(Strategy):
    """Four-timeframe averaged RSI and Stochastic long/short with profit exits.

    FMZ index 4053 (Multi-Timeframe-RSI-and-Stochastics-Strategy.md). Entry long
    when average RSI<=30 and average Stoch<=20; short when averages exceed 70/80.
    Exits require oscillator recovery plus price vs entry average. Source
    ``period: 1h`` on ``1-HOUR-LAST-EXTERNAL`` with W/D/4H/1H feeds.
    Entry stoch thresholds follow Pine ``stochoversold``/``stochoverbought`` (30/70),
    not the unused GRP1 20/80 display levels.
    2026-08-18: fix entry stoch oversold/overbought defaults (20/80 → 30/70).

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The source
    exits only in profit, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position without
    a strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MtfRsiStochAvgFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        specs = (config.tf1_spec, config.tf2_spec, config.tf3_spec, config.tf4_spec)
        k_len = int(config.stoch_length)
        k_smooth = int(config.stoch_smooth)
        hist = max(k_len + k_smooth + 2, int(config.rsi_length) + 2)
        self._feeds = [
            _TfOsc(
                _derive_bar_type(config.instrument_id, spec),
                RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER),
                k_len,
                k_smooth,
                deque(maxlen=hist),
                deque(maxlen=hist),
                deque(maxlen=hist),
                deque(maxlen=k_smooth + 2),
            )
            for spec in specs
        ]
        self._feed_map = {feed.bar_type: feed for feed in self._feeds}
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for feed in self._feeds:
            self.request_bars(feed.bar_type, start=start)
            self.subscribe_bars(feed.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            feed = self._feed_map.get(data.bar_type)
            if feed is not None:
                feed.update(data)

    def on_bar(self, bar: Bar) -> None:
        feed = self._feed_map.get(bar.bar_type)
        if feed is not None:
            feed.update(bar)
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        avgs = self._averages()
        if avgs is None or self._has_pending():
            return
        avg_rsi, avg_stoch = avgs
        close = bar.close.as_double()
        # ``portfolio.net_position`` is a signed Decimal; the entry price lives on the position record.
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg_px = float(positions[0].avg_px_open) if positions else 0.0

        if is_long:
            if (
                avg_stoch >= float(self.config.stoch_exit_high)
                and avg_rsi >= float(self.config.rsi_exit_mid)
                and close >= avg_px > 0.0
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if is_short:
            if (
                avg_stoch <= float(self.config.stoch_exit_low)
                and avg_rsi <= float(self.config.rsi_exit_mid)
                and close <= avg_px > 0.0
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        if (
            avg_rsi <= float(self.config.rsi_oversold)
            and avg_stoch <= float(self.config.stoch_oversold)
            and not is_long
        ):
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif (
            avg_rsi >= float(self.config.rsi_overbought)
            and avg_stoch >= float(self.config.stoch_overbought)
            and not is_short
        ):
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _averages(self) -> tuple[float, float] | None:
        rsi_vals: list[float] = []
        stoch_vals: list[float] = []
        for feed in self._feeds:
            if feed.rsi_value is None or feed.stoch_value is None:
                return None
            rsi_vals.append(feed.rsi_value)
            stoch_vals.append(feed.stoch_value)
        return sum(rsi_vals) / len(rsi_vals), sum(stoch_vals) / len(stoch_vals)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for feed in self._feeds:
            self.unsubscribe_bars(feed.bar_type)

    def on_reset(self) -> None:
        for feed in self._feeds:
            feed.rsi.reset()
            feed.highs.clear()
            feed.lows.clear()
            feed.closes.clear()
            feed.k_raw.clear()
            feed.rsi_value = None
            feed.stoch_value = None
        self._exit_pending = False
        self._deferred_entry = None
