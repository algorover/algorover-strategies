from __future__ import annotations

from datetime import timedelta
from collections import deque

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ar-mb-donchian-retest"



class DonchianRetestConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Managed configuration for Donchian sweep and held-retest episodes."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    fast_ema_period: PositiveInt = 10
    slow_ema_period: PositiveInt = 50
    pullback_tolerance_bps: PositiveFloat = 100.0
    min_trend_spread_bps: PositiveFloat = 20.0
    min_body_fraction: PositiveFloat = 0.2
    stop_loss_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 6.0
    max_hold_bars: PositiveInt = 24
    cooldown_bars: PositiveInt = 3
    allow_long: bool = False
    allow_short: bool = True
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    manage_stop: bool = False
    max_total_exposure_fraction: PositiveFloat = 1.0
    lookback: PositiveInt = 12
    compression_bps: PositiveFloat = 80.0
    entry_offset_bps: PositiveFloat = 1.0
    exit_offset_bps: PositiveFloat = 0.1
    entry_ttl_bars: PositiveInt = 3
    use_trend_exit: bool = False
    trend_confirmation: bool = False
    breakout_displacement_bps: float = 0.0
    passive_time_exit: bool = False
    signal_mode: str = "failed_break"
    entry_wick_fraction: float = 0.0
    entry_mode: str = "retest"
    min_reclaim_close_location: float = 0.0
    bracket_mode: str = "fixed"
    range_stop_fraction: PositiveFloat = 0.5
    range_target_fraction: PositiveFloat = 0.5
    min_range_bracket_pct: PositiveFloat = 0.05
    min_channel_width_bps: float = 0.0
    episode_wait_bars: PositiveInt = 5
    min_reward_risk: PositiveFloat = 1.5
    min_target_bps: PositiveFloat = 10.0
    episode_target_fraction: PositiveFloat = 1.0
    confirmation_price_trend: bool = False
    long_confirmation_price_trend: bool = False
    maker_invalidation_exit: bool = False
    maker_stop_max_multiple: PositiveFloat = 2.0


class DonchianRetest(Strategy):
    """Trade completed Donchian sweeps followed by a distinct held retest.

    The default shorts failed highs in a downward EMA trend, targeting the
    frozen prior-range midpoint. Ordinary invalidation may attempt one passive
    reduction for at most one completed bar; larger observed gaps and faults
    bypass that attempt. Bar-based checks cannot guarantee a stop-fill price.

    Managed Runtime sizing includes current equity, gross and reserved exposure.
    Post-only entries remain resting until a later market event or cancellation.
    Stops and targets use actual average fills on completed closes; exits cancel
    orders and latch reduce-only closure until flat. Candle replay cannot establish
    queue priority or executable liquidity.
    """

    def __init__(self, config: DonchianRetestConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        requested_signal_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.signal_bar_spec}",
        )
        if config.bar_type.spec.timedelta == requested_signal_bar_type.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested_signal_bar_type
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )
        self._validate_warmup()
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self._hold_bars = 0
        self._cooldown_remaining = 0
        self._exit_pending = False
        self._history = deque(maxlen=512)
        self._pending_bars = 0
        self._limit_reference = 0.0
        self._soft_exit_pending = False
        self._soft_exit_bars = 0
        self._soft_exit_max_bars = config.entry_ttl_bars
        self._soft_exit_one_shot = self._soft_exit_attempted = False
        self._invalidation_reference = None
        self._signal_range_pct = 0.0
        self._entry_range_pct = 0.0
        self._signal_sweep_price = self._entry_sweep_price = 0.0
        self._signal_target_price = self._entry_target_price = 0.0
        self._armed_episode = None
        self._entry_side = 0
        self._faulted = self._stopping = self._opening_pending = False
        self._cancel_requested = self._draining_exit = False
        self._soft_exit_submitted = self._draining_soft_exit = False
        self._protecting = False
        self._soft_exit_price = 0.0
        self._soft_exit_is_long = False
        self._last_bar_ns = None

    def _validate_config(self) -> None:
        if not 0 < self.config.episode_target_fraction <= 1:
            raise ValueError("episode_target_fraction must be within (0, 1]")
        if self.config.min_channel_width_bps < 0:
            raise ValueError("min_channel_width_bps must be nonnegative")
        if (self.config.signal_mode == "breakout"
                and self.config.min_channel_width_bps > self.config.compression_bps):
            raise ValueError("minimum channel width exceeds breakout compression ceiling")
        if not 0 <= self.config.min_reclaim_close_location <= 1:
            raise ValueError("min_reclaim_close_location must be within [0, 1]")
        if self.config.entry_mode not in {"retest", "join"}:
            raise ValueError("entry_mode must be retest or join")
        if self.config.bracket_mode not in {"fixed", "range", "sweep", "episode"}:
            raise ValueError("unsupported bracket_mode")
        if ((self.config.bracket_mode == "episode") != (self.config.signal_mode == "held_retest")):
            raise ValueError("held_retest requires the frozen episode bracket")
        if self.config.bracket_mode == "sweep" and self.config.signal_mode != "failed_break":
            raise ValueError("sweep invalidation requires failed-break signals")
        if self.config.min_range_bracket_pct >= 100:
            raise ValueError("min_range_bracket_pct must be below 100")
        if self.config.signal_mode not in {"breakout", "failed_break", "held_retest"}:
            raise ValueError("unsupported signal_mode")
        if not 0 <= self.config.entry_wick_fraction <= 1:
            raise ValueError("entry_wick_fraction must be within [0, 1]")
        if self.config.fast_ema_period >= self.config.slow_ema_period:
            raise ValueError("fast_ema_period 必须小于 slow_ema_period")
        if self.config.min_body_fraction > 1.0:
            raise ValueError("min_body_fraction 必须小于等于 1")
        if self.config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if self.config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if not 0.01 <= self.config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        if not 0.01 <= self.config.take_profit_pct < 100.0:
            raise ValueError("take_profit_pct must be in [0.01, 100)")
        if not self.config.allow_long and not self.config.allow_short:
            raise ValueError("allow_long 与 allow_short 至少启用一个")

    def _validate_warmup(self) -> None:
        required = self.signal_bar_type.spec.timedelta * self.config.slow_ema_period
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(
                f"warmup_days 仅提供 {available}，至少需要 {required}",
            )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        timestamp = getattr(bar, "ts_event", None)
        previous = getattr(self, "_last_bar_ns", None)
        if timestamp is not None:
            self._last_bar_ns = timestamp
            interval = int(self.signal_bar_type.spec.timedelta.total_seconds() * 1_000_000_000)
            if previous is not None and (timestamp <= previous or timestamp - previous > 2 * interval):
                self._faulted = True
                self._run_exit_latch()
                return

        indicators_ready = self.fast_ema.initialized and self.slow_ema.initialized
        prior_fast = self.fast_ema.value
        prior_slow = self.slow_ema.value
        self._update_indicators(bar)
        if self._exit_pending:
            self._run_exit_latch()
            return
        if self._soft_exit_pending:
            if self._is_flat():
                self.cancel_all_orders(self.config.instrument_id)
                self._soft_exit_pending = False
            else:
                mark = bar.close.as_double()
                entry = self._average_entry_price()
                distance = DonchianRetest._bracket_percentages(self)[0] / 100.0
                is_long = self.portfolio.is_net_long(self.config.instrument_id)
                stop = entry is None or (mark <= entry * (1.0 - distance) if is_long else mark >= entry * (1.0 + distance))
                reference = getattr(self, "_invalidation_reference", None)
                deteriorated = False
                if reference is not None:
                    side, original_entry, original_distance, multiple = reference
                    original_stop = original_entry - side * original_distance
                    stop = side * (mark - original_stop) <= 0
                    deteriorated = side * (original_entry - mark) > multiple * original_distance
                    if (1 if is_long else -1) != side:
                        self._faulted = True
                        deteriorated = True
                self._soft_exit_bars += 1
                if deteriorated or stop or self._soft_exit_bars >= getattr(self, "_soft_exit_max_bars", self.config.entry_ttl_bars):
                    self._soft_exit_pending = False
                    self._run_exit_latch()
                elif not getattr(self, "_soft_exit_submitted", False):
                    self._continue_passive_exit()
                return
        close = bar.close.as_double()
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._cancel_opening_remainder()
            self._manage_position(close, is_long=True)
            return
        if self.portfolio.is_net_short(self.config.instrument_id):
            self._cancel_opening_remainder()
            self._manage_position(close, is_long=False)
            return
        if not indicators_ready:
            return
        if self._has_pending_orders():
            self._pending_bars += 1
            if self._pending_bars >= self.config.entry_ttl_bars:
                self.cancel_all_orders(self.config.instrument_id)
                self._pending_bars = 0
            return

        self._reset_flat_state()
        if (getattr(self, "_faulted", False) or getattr(self, "_stopping", False)
                or getattr(self, "_opening_pending", False)):
            return
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return

        direction = self._signal(bar, prior_fast, prior_slow)
        if direction == "LONG":
            self._enter(OrderSide.BUY, close)
        elif direction == "SHORT":
            self._enter(OrderSide.SELL, close)

    def _signal(self, bar, fast, slow):
        prior = list(self._history)[:-1]
        n = self.config.lookback
        if len(prior) < n:
            return None
        hi = max(x[1] for x in prior[-n:])
        lo = min(x[2] for x in prior[-n:])
        close = bar.close.as_double()
        before = prior[-1][3]
        if self.config.signal_mode == "held_retest":
            return self._held_retest_signal(bar, fast, slow, hi, lo)
        self._signal_range_pct = (hi-lo)/close*100.0 if close > 0 else 0.0
        if self._signal_range_pct * 100 < getattr(self.config, "min_channel_width_bps", 0.0):
            return None
        if (self.config.signal_mode == "breakout"
                and self._signal_range_pct * 100 > self.config.compression_bps):
            return None
        displacement = self.config.breakout_displacement_bps / 10000.0
        if self.config.signal_mode == "failed_break":
            width = bar.high.as_double()-bar.low.as_double()
            location = (close-bar.low.as_double())/width if width > 0 else 0.5
            confirmation = getattr(self.config, "min_reclaim_close_location", 0.0)
            failed_low = bar.low.as_double() < lo * (1.0 - displacement) and close > lo
            failed_high = bar.high.as_double() > hi * (1.0 + displacement) and close < hi
            if self.config.allow_long and failed_low and not failed_high and location >= confirmation and (not self.config.trend_confirmation or fast > slow):
                self._limit_reference = lo-(lo-bar.low.as_double())*self.config.entry_wick_fraction
                self._signal_sweep_price = bar.low.as_double()
                return "LONG"
            if self.config.allow_short and failed_high and not failed_low and location <= 1-confirmation and (not self.config.trend_confirmation or fast < slow):
                self._limit_reference = hi+(bar.high.as_double()-hi)*self.config.entry_wick_fraction
                self._signal_sweep_price = bar.high.as_double()
                return "SHORT"
            return None
        if self.config.allow_long and close > hi * (1.0 + displacement) and before <= hi and (not self.config.trend_confirmation or fast > slow):
            self._limit_reference = hi
            return "LONG"
        if self.config.allow_short and close < lo * (1.0 - displacement) and before >= lo and (not self.config.trend_confirmation or fast < slow):
            self._limit_reference = lo
            return "SHORT"
        return None

    def _held_retest_signal(self, bar, fast, slow, hi, lo):
        """Arm a completed sweep, then require a distinct completed held retest."""
        c = self.config
        close, high, low, opened = (bar.close.as_double(), bar.high.as_double(),
                                  bar.low.as_double(), bar.open.as_double())
        if close <= 0:
            return None
        episode = getattr(self, "_armed_episode", None)
        displacement = c.breakout_displacement_bps / 10000
        if episode is not None:
            episode["age"] += 1
            side = episode["side"]
            midpoint = (episode["hi"] + episode["lo"]) / 2
            trend_ok = not c.trend_confirmation or side * (fast - slow) > 0
            invalid = low <= episode["extreme"] if side > 0 else high >= episode["extreme"]
            spent = high >= midpoint if side > 0 else low <= midpoint
            if episode["age"] > c.episode_wait_bars or not trend_ok or invalid or spent:
                self._armed_episode = None
                return None
            tolerance = c.pullback_tolerance_bps / 10000
            if side > 0:
                held = low <= episode["lo"] * (1 + tolerance) and close > episode["lo"] * (1 + displacement) and close > opened
            else:
                held = high >= episode["hi"] * (1 - tolerance) and close < episode["hi"] * (1 - displacement) and close < opened
            if not held:
                return None
            require_rejoin = (getattr(c, "confirmation_price_trend", False)
                              or (side > 0 and getattr(c, "long_confirmation_price_trend", False)))
            if require_rejoin and side * (close - fast) <= 0:
                self._armed_episode = None
                return None
            # The confirmation close is conservative versus a subsequent maker
            # quote behind it. Never chase a reclaim with no remaining room.
            target = close + (midpoint - close) * getattr(c, "episode_target_fraction", 1.0)
            reward = side * (target - close) / close * 10000
            risk = max(c.min_range_bracket_pct * 100,
                       side * (close - episode["extreme"]) / close * 10000)
            self._armed_episode = None
            if reward < c.min_target_bps or reward < c.min_reward_risk * risk:
                return None
            self._signal_range_pct = episode["width_pct"]
            self._signal_sweep_price = episode["extreme"]
            self._signal_target_price = target
            self._limit_reference = close
            return "LONG" if side > 0 else "SHORT"
        width = (hi - lo) / close * 100
        if width * 100 < c.min_channel_width_bps:
            return None
        failed_low = low < lo * (1 - displacement) and close > lo
        failed_high = high > hi * (1 + displacement) and close < hi
        side = 0
        if failed_low and not failed_high and c.allow_long and (not c.trend_confirmation or fast > slow):
            side = 1
        elif failed_high and not failed_low and c.allow_short and (not c.trend_confirmation or fast < slow):
            side = -1
        if side:
            self._armed_episode = dict(side=side, hi=hi, lo=lo,
                extreme=low if side > 0 else high, width_pct=width, age=0)
        return None

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._history.append((bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), close))
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _manage_position(self, close: float, *, is_long: bool) -> None:
        self._hold_bars += 1
        entry = self._average_entry_price()
        if entry is None or entry <= 0.0:
            # Open position without a usable average fill: never leave it unprotected.
            self._cooldown_remaining = self.config.cooldown_bars
            self._run_exit_latch()
            return
        mode = getattr(self.config, "bracket_mode", "fixed")
        if ((mode in {"range", "sweep", "episode"} and self._entry_range_pct <= 0)
                or (mode in {"sweep", "episode"} and getattr(self, "_entry_sweep_price", 0.0) <= 0)
                or (mode == "episode" and (self._entry_side * (entry - self._entry_sweep_price) <= 0
                    or self._entry_side * (self._entry_target_price - entry) <= 0))):
            self._faulted = True
            self._run_exit_latch()
            return

        stop_pct, target_pct = DonchianRetest._bracket_percentages(self)
        if is_long:
            stop_hit = close * 100.0 <= entry * (100.0 - stop_pct)
            target_hit = close * 100.0 >= entry * (100.0 + target_pct)
            trend_broken = close < self.slow_ema.value
        else:
            stop_hit = close * 100.0 >= entry * (100.0 + stop_pct)
            target_hit = close * 100.0 <= entry * (100.0 - target_pct)
            trend_broken = close > self.slow_ema.value

        invalid = (self.config.use_trend_exit and trend_broken) or self._hold_bars >= self.config.max_hold_bars
        if stop_hit or target_hit:
            self._cooldown_remaining = self.config.cooldown_bars
            adverse = abs(close - entry)
            planned_stop = entry * stop_pct / 100
            passive = (stop_hit and getattr(self.config, "maker_invalidation_exit", False)
                       and adverse <= planned_stop * self.config.maker_stop_max_multiple)
            logger = getattr(self, "log", None)
            if stop_hit and logger is not None:
                side = 1 if is_long else -1
                logger.info(f"Invalidation exit side={side} original_entry={entry:.12g} "
                            f"original_stop={entry-side*planned_stop:.12g} mark={close:.12g} "
                            f"mode={'one_bar_maker' if passive else 'market'}")
            if passive:
                self._start_passive_exit(close, is_long=is_long, grace_bars=1,
                                         original_stop=(entry, planned_stop))
            else:
                self._run_exit_latch()
        elif invalid:
            self._cooldown_remaining = self.config.cooldown_bars
            if self.config.passive_time_exit:
                self._start_passive_exit(close, is_long=is_long)
            else:
                self._run_exit_latch()
        else:
            self._ensure_passive_target(entry, is_long=is_long)

    def _start_passive_exit(self, close: float, *, is_long: bool, grace_bars: int | None = None,
                            original_stop: tuple[float, float] | None = None) -> None:
        self._soft_exit_pending = True
        self._soft_exit_bars = 0
        self._soft_exit_max_bars = (grace_bars if grace_bars is not None
                                    else getattr(self.config, "entry_ttl_bars", 1))
        self._soft_exit_one_shot = grace_bars == 1
        self._soft_exit_attempted = False
        self._invalidation_reference = ((1 if is_long else -1, original_stop[0], original_stop[1],
                                        self.config.maker_stop_max_multiple)
                                       if original_stop is not None else None)
        self._soft_exit_submitted = False
        offset = getattr(self.config, "exit_offset_bps", self.config.entry_offset_bps) / 10000.0
        tick = float(getattr(self.instrument, "price_increment", 0.0))
        self._soft_exit_price = (max(close * (1 + offset), close + tick) if is_long
                                 else min(close * (1 - offset), close - tick))
        self._soft_exit_is_long = is_long
        self._continue_passive_exit()

    def _continue_passive_exit(self) -> None:
        if getattr(self, "_draining_soft_exit", False) or self._exit_pending:
            return
        self._draining_soft_exit = True
        try:
            if (getattr(self, "_soft_exit_one_shot", False)
                    and getattr(self, "_soft_exit_attempted", False)
                    and not self._soft_exit_submitted):
                self._run_exit_latch()
                return
            if self._soft_exit_submitted:
                positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
                if not positions:
                    self._soft_exit_pending = False
                    return
                orders = list(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id))
                orders += list(self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))
                orders = list({getattr(o, "client_order_id", id(o)): o for o in orders}.values())
                if (len(orders) == 1 and orders[0].is_reduce_only
                        and orders[0].order_type == OrderType.LIMIT
                        and abs(float(orders[0].leaves_qty) - float(positions[0].quantity)) <= 1e-12):
                    return
                if getattr(self, "_soft_exit_one_shot", False):
                    self._run_exit_latch()
                    return
                self._soft_exit_submitted = False
            if self._has_pending_orders():
                if not self._cancel_requested:
                    self._cancel_requested = True
                    self.cancel_all_orders(self.config.instrument_id)
                if self._has_pending_orders():
                    return
            self._cancel_requested = False
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if not positions:
                self._soft_exit_pending = False
                return
            self._soft_exit_submitted = True
            self._soft_exit_attempted = True
            self.submit_order(self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if self._soft_exit_is_long else OrderSide.BUY,
                quantity=positions[0].quantity,
                price=self.instrument.make_price(self._soft_exit_price),
                post_only=True, reduce_only=True,
            ))
        finally:
            self._draining_soft_exit = False

    def _cancel_opening_remainder(self) -> None:
        for order in self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            if not order.is_reduce_only and not getattr(order, "is_pending_cancel", False):
                self.cancel_order(order)

    def _bracket_percentages(self) -> tuple[float, float]:
        """Freeze the pre-entry channel width; later bars cannot expand risk."""
        c = self.config
        width = getattr(self, "_entry_range_pct", 0.0)
        mode = getattr(c, "bracket_mode", "fixed")
        if mode in {"range", "sweep", "episode"} and width > 0:
            floor = c.min_range_bracket_pct
            if mode in {"sweep", "episode"}:
                entry = self._average_entry_price()
                if entry is not None and entry > 0:
                    distance = self._entry_side * (entry - self._entry_sweep_price) / entry * 100
                    if mode == "episode":
                        reward = self._entry_side * (self._entry_target_price - entry) / entry * 100
                        return min(99.0, max(floor, distance)), min(99.0, max(0.0, reward))
                    return (min(99.0, max(floor, distance)),
                            min(99.0, max(floor, width*c.range_target_fraction)))
            return (min(99.0, max(floor, width*c.range_stop_fraction)),
                    min(99.0, max(floor, width*c.range_target_fraction)))
        return float(c.stop_loss_pct), float(c.take_profit_pct)

    def _ensure_passive_target(self, entry: float, *, is_long: bool) -> None:
        if self._has_pending_orders():
            return
        for position in self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            distance = DonchianRetest._bracket_percentages(self)[1] / 100.0
            price = entry * (1.0 + distance if is_long else 1.0 - distance)
            order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if is_long else OrderSide.BUY,
                quantity=position.quantity,
                price=self.instrument.make_price(price),
                post_only=True,
                reduce_only=True,
            )
            self.submit_order(order)
            return

    def _is_flat(self) -> bool:
        instrument_id = self.config.instrument_id
        return not (
            self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id)
        )

    def _protect_actual_position(self) -> None:
        """Protect fills immediately, without racing opening or target cancels."""
        if getattr(self, "_protecting", False):
            return
        if self._exit_pending or getattr(self, "_stopping", False):
            self._run_exit_latch()
            return
        if self._soft_exit_pending:
            self._continue_passive_exit()
            return
        self._protecting = True
        try:
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if not positions:
                return
            if (getattr(self.config, "bracket_mode", "fixed") in {"range", "sweep", "episode"}
                    and getattr(self, "_entry_range_pct", 0.0) <= 0):
                self._faulted = True
                self._run_exit_latch()
                return

            def working():
                orders = list(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id))
                orders += list(self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))
                return list({getattr(o, "client_order_id", id(o)): o for o in orders}.values())

            orders = working()
            if any(not order.is_reduce_only for order in orders):
                self._cancel_opening_remainder()
                orders = working()
                if any(not order.is_reduce_only for order in orders):
                    return  # Opening-cancel acknowledgement owns the continuation.
            if any(order.order_type == OrderType.MARKET for order in orders):
                return
            if orders:
                actual = float(positions[0].quantity)
                if len(orders) == 1 and abs(float(orders[0].leaves_qty) - actual) <= 1e-12:
                    return  # A partial target's leaves already cover the residual.
                for order in orders:
                    if not getattr(order, "is_pending_cancel", False):
                        self.cancel_order(order)
                if self._has_pending_orders():
                    return  # Never overlap stale and replacement reduce orders.
            entry = self._average_entry_price()
            if entry is not None and entry > 0:
                if (getattr(self.config, "bracket_mode", "fixed") == "episode"
                        and (self._entry_side * (entry - self._entry_sweep_price) <= 0
                             or self._entry_side * (self._entry_target_price - entry) <= 0)):
                    self._faulted = True
                    self._run_exit_latch()
                    return
                self._ensure_passive_target(entry, is_long=self.portfolio.is_net_long(self.config.instrument_id))
        finally:
            self._protecting = False

    def _run_exit_latch(self) -> None:
        """Wait for cancel acknowledgements, then drain actual residual quantity."""
        self._exit_pending = True
        self._soft_exit_pending = False
        if getattr(self, "is_exiting", lambda: False)():
            return
        if getattr(self, "_draining_exit", False):
            self._drain_again = True
            return
        self._draining_exit = True
        try:
            limit = getattr(self.config, "market_exit_max_attempts", 100)
            for _ in range(limit):
                self._drain_again = False
                orders = list(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id))
                orders += list(self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))
                if any(order.is_reduce_only and order.order_type == OrderType.MARKET for order in orders):
                    return  # Partial/inflight close: never cancel or duplicate it.
                if orders:
                    if not getattr(self, "_cancel_requested", False):
                        if not self._shutdown_action_allowed():
                            return
                        self._cancel_requested = True
                        self.cancel_all_orders(self.config.instrument_id)
                    if self._has_pending_orders():
                        if getattr(self, "_stopping", False) and self._drain_again and not self._cancel_requested:
                            continue
                        return
                self._cancel_requested = False
                if not self._is_flat():
                    if not self._shutdown_action_allowed():
                        return
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    if self._drain_again:
                        continue
                    return
                if not self._has_pending_orders():
                    self._exit_pending = False
                    self._opening_pending = False
                    return
            if (getattr(self, "_stopping", False)
                    and getattr(self, "_stop_attempts", 0) >= limit
                    and (not self._is_flat() or self._has_pending_orders())):
                self._shutdown_action_allowed()  # Report exhausted budget once.
        finally:
            self._draining_exit = False

    def _shutdown_action_allowed(self) -> bool:
        """Reuse the existing bounded exit-attempt setting, without a timer."""
        if not getattr(self, "_stopping", False):
            return True
        attempts = getattr(self, "_stop_attempts", 0)
        if attempts >= getattr(self.config, "market_exit_max_attempts", 100):
            self._faulted = True
            if not getattr(self, "_shutdown_limit_reported", False):
                self._shutdown_limit_reported = True
                self.log.error("Shutdown retry limit reached with unresolved orders or exposure")
            return False
        self._stop_attempts = attempts + 1
        return True

    def on_order_accepted(self, event) -> None:
        self._cancel_requested = False
        if self._exit_pending or getattr(self, "_stopping", False):
            self._run_exit_latch()
        elif self._soft_exit_pending:
            self._continue_passive_exit()
        else:
            self._protect_actual_position()

    def on_order_filled(self, event) -> None:
        client_id = getattr(event, "client_order_id", None)
        if client_id is not None and self.cache.order(client_id) is None:
            self._faulted = True
            self._exit_pending = True
            self._soft_exit_pending = False
            if not getattr(self, "_draining_exit", False):
                self._run_exit_latch()
            return
        if not self._has_pending_orders():
            self._opening_pending = False
            self._soft_exit_submitted = False
        if self._exit_pending or getattr(self, "_stopping", False):
            self._run_exit_latch()
        elif self._soft_exit_pending:
            self._continue_passive_exit()
        else:
            self._protect_actual_position()

    def on_order_canceled(self, event) -> None:
        self._opening_pending = False
        self._cancel_requested = False
        if not self._has_pending_orders():
            self._soft_exit_submitted = False
        if self._exit_pending or getattr(self, "_stopping", False):
            self._run_exit_latch()
        elif self._soft_exit_pending:
            self._continue_passive_exit()
        else:
            self._protect_actual_position()

    def on_position_opened(self, event) -> None:
        self._protect_actual_position()

    def on_position_changed(self, event) -> None:
        self._protect_actual_position()

    def on_order_rejected(self, event) -> None:
        one_shot = (self._soft_exit_pending and getattr(self, "_soft_exit_one_shot", False)
                    and getattr(self, "_soft_exit_attempted", False))
        self._opening_pending = False
        self._cancel_requested = False
        self._soft_exit_submitted = False
        if one_shot:
            self._soft_exit_pending = False
            self._exit_pending = True
            if not getattr(self, "_draining_exit", False):
                self._run_exit_latch()
            return
        # Normal operation retries only on later bars. Shutdown has a finite
        # event-driven budget; reentrant callbacks request an iterative pass.
        if getattr(self, "_stopping", False) and self._exit_pending:
            self._run_exit_latch()

    def on_order_denied(self, event) -> None:
        self._faulted = True
        self._exit_pending = True
        self._soft_exit_pending = False
        self._opening_pending = False
        self._cancel_requested = False
        if not getattr(self, "_draining_exit", False):
            self._run_exit_latch()

    def on_order_expired(self, event) -> None:
        self.on_order_denied(event)

    def on_order_cancel_rejected(self, event) -> None:
        self._cancel_requested = False
        client_id = getattr(event, "client_order_id", None)
        order = self.cache.order(client_id) if client_id is not None else None
        if order is not None and order.is_closed:
            # A full/late fill can beat our opening-remainder cancellation.
            # Confirmed terminal state is not an unresolved exchange failure.
            if not self._has_pending_orders():
                self._opening_pending = False
            if self._exit_pending or getattr(self, "_stopping", False):
                self._run_exit_latch()
            elif self._soft_exit_pending:
                self._continue_passive_exit()
            else:
                self._protect_actual_position()
            return
        self._faulted = True
        self._exit_pending = True
        self._soft_exit_pending = False
        if not getattr(self, "_draining_exit", False):
            self._run_exit_latch()

    def on_market_exit(self) -> None:
        self._stopping = self._faulted = True
        self._exit_pending = True
        self._soft_exit_pending = False

    def on_position_closed(self, event) -> None:
        self._invalidation_reference = None
        self._soft_exit_one_shot = self._soft_exit_attempted = False
        self._soft_exit_pending = False
        self._soft_exit_submitted = False
        if self._has_pending_orders():
            self._run_exit_latch()  # A late opening remainder must not reopen us.
            return
        if self._exit_pending and self._is_flat() and not self._has_pending_orders():
            self._exit_pending = False

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        for position in positions:
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _enter(self, side: OrderSide, price: float) -> None:
        if (getattr(self, "_faulted", False) or getattr(self, "_stopping", False)
                or self._exit_pending or getattr(self, "_opening_pending", False)
                or self._has_pending_orders() or not self._is_flat()):
            return
        offset = self.config.entry_offset_bps / 10000.0
        # A join still rests behind the completed close and cannot fill from the
        # signal bar. It removes conditional deep-retest selection, not maker
        # or account-risk constraints.
        reference = price if self.config.entry_mode == "join" else (self._limit_reference or price)
        tick = float(getattr(self.instrument, "price_increment", 0.0))
        limit = (min(reference, price * (1 - offset), price - tick) if side == OrderSide.BUY
                 else max(reference, price * (1 + offset), price + tick))
        rounded_price = self.instrument.make_price(limit)
        if getattr(self.config, "bracket_mode", "fixed") == "episode":
            direction = 1 if side == OrderSide.BUY else -1
            sweep = getattr(self, "_signal_sweep_price", 0.0)
            target = getattr(self, "_signal_target_price", 0.0)
            if (sweep <= 0 or target <= 0 or direction * (float(rounded_price) - sweep) <= 0
                    or direction * (target - float(rounded_price)) <= 0):
                return  # Known incompatible quote: consume setup, never submit.
        quantity = self._qty(float(rounded_price))
        if quantity is None:
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            price=rounded_price,
            post_only=True,
        )
        self._pending_bars = 0
        self._entry_range_pct = self._signal_range_pct
        self._entry_sweep_price = getattr(self, "_signal_sweep_price", 0.0)
        self._entry_target_price = getattr(self, "_signal_target_price", 0.0)
        self._entry_side = 1 if side == OrderSide.BUY else -1
        self._hold_bars = 0
        self._opening_pending = True
        self.submit_order(order)

    def _qty(self, price: float) -> Quantity | None:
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

    def _reset_flat_state(self) -> None:
        if self._hold_bars > 0:
            self._hold_bars = 0
            self._entry_range_pct = 0.0
            self._entry_sweep_price = 0.0
            self._entry_target_price = 0.0
            self._entry_side = 0

    def on_stop(self) -> None:
        if not getattr(self, "_stopping", False):
            self._stop_attempts = 0
            self._shutdown_limit_reported = False
        self._stopping = self._faulted = True
        self._run_exit_latch()
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self._invalidation_reference = None
        self._soft_exit_one_shot = self._soft_exit_attempted = False
        self._soft_exit_max_bars = self.config.entry_ttl_bars
        self._signal_target_price = self._entry_target_price = 0.0
        self._armed_episode = None
        self._protecting = False
        self._signal_sweep_price = self._entry_sweep_price = 0.0
        self._entry_side = 0
        self._stop_attempts = 0
        self._shutdown_limit_reported = False
        self._faulted = self._stopping = self._opening_pending = False
        self._cancel_requested = self._draining_exit = False
        self._soft_exit_submitted = self._draining_soft_exit = False
        self._last_bar_ns = None
        self._soft_exit_pending = False
        self._soft_exit_bars = 0
        self._signal_range_pct = 0.0
        self._entry_range_pct = 0.0
        self._history.clear()
        self._pending_bars = 0
        self._limit_reference = 0.0
        self.fast_ema.reset()
        self.slow_ema.reset()
        self._hold_bars = 0
        self._cooldown_remaining = 0
        self._exit_pending = False
