from __future__ import annotations

from collections import deque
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

STRATEGY_SLUG = "lazy-elastic-grid-flip"
# The grid has 9 lines (offsets -4..4), so grid_count // 2 must stay <= 4.
MAX_GRID_COUNT = 9


def _lazy_update(current: float, previous: float | None, lzf: float) -> float:
    if previous is None:
        return current
    sign = 1.0 if current >= 0 else -1.0
    if current == previous:
        return current
    upper = previous + lzf * abs(previous) * sign
    lower = previous - lzf * abs(previous) * sign
    if current > upper:
        return current
    if current < lower:
        return current
    return previous


def _linreg(values: deque[float], length: int) -> float:
    window = list(values)[-length:]
    if len(window) < length:
        return window[-1]
    n = length
    sum_x = (n - 1) * n / 2.0
    sum_x2 = (n - 1) * n * (2 * n - 1) / 6.0
    sum_y = sum(window)
    sum_xy = sum(i * y for i, y in enumerate(window))
    denom = n * sum_x2 - sum_x * sum_x
    if denom == 0:
        return window[-1]
    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    return intercept + slope * (n - 1)


class _GridEngine:
    def __init__(
        self,
        *,
        smooth_length: int,
        laziness: float,
        grid_interval: float,
        grid_count: int,
        elasticity_abs: float,
        cooldown: int,
        use_extremes: bool,
        reset_on_lma_change: bool,
    ) -> None:
        if not 1 <= grid_count <= MAX_GRID_COUNT:
            raise ValueError(f"grid_count must be in [1, {MAX_GRID_COUNT}]")
        self.smooth_length = smooth_length
        self.laziness = laziness
        self.grid_interval = grid_interval
        self.grid_count = grid_count
        self.elasticity_abs = elasticity_abs
        self.cooldown = cooldown
        self.use_extremes = use_extremes
        self.reset_on_lma_change = reset_on_lma_change
        self._closes: deque[float] = deque(maxlen=max(smooth_length + 5, 20))
        self._highs: deque[float] = deque(maxlen=5)
        self._lows: deque[float] = deque(maxlen=5)
        self._lma_prev: float | None = None
        self._ap = 0.0
        self._next_up = 0.0
        self._next_dn = 0.0
        self._last_signal = 0
        self._last_signal_index = 0
        self._signal_line = 0.0
        self._buy_history: deque[bool] = deque(maxlen=5)
        self._sell_history: deque[bool] = deque(maxlen=5)

    def _grid_lines(self, ap: float) -> list[float]:
        gi = ap * self.grid_interval
        return [ap + gi * offset for offset in range(-4, 5)]

    def update(
        self,
        *,
        open_: float,
        high: float,
        low: float,
        close: float,
    ) -> tuple[bool, bool, float]:
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        if len(self._closes) < self.smooth_length:
            return False, False, 0.0

        ma = _linreg(self._closes, self.smooth_length)
        lma = _lazy_update(ma, self._lma_prev, self.laziness)
        old_lma = self._lma_prev
        lma_changed = old_lma is not None and lma != old_lma
        if self._lma_prev is None or lma_changed:
            self._ap = lma
            self._next_up = lma + lma * self.grid_interval
            self._next_dn = lma - lma * self.grid_interval
        else:
            if ma > lma:
                self._ap = min(self._ap + self.elasticity_abs, self._next_up)
            elif ma < lma:
                self._ap = max(self._ap - self.elasticity_abs, self._next_dn)
        self._lma_prev = lma

        gi = self._ap * self.grid_interval
        grid = self._grid_lines(self._ap)
        half = self.grid_count // 2
        start = 4 - half
        end = 4 + half

        prev_high = self._highs[-2] if len(self._highs) >= 2 else high
        prev_low = self._lows[-2] if len(self._lows) >= 2 else low
        prev_close = self._closes[-2] if len(self._closes) >= 2 else close

        buy_index = 0
        sell_index = 0
        for idx in range(start, end + 1):
            level = grid[idx]
            if self.use_extremes:
                if prev_low < level <= high:
                    sell_index = idx
                if prev_high > level >= low:
                    buy_index = idx
            else:
                if prev_close < level <= close:
                    sell_index = idx
                if prev_close > level >= close:
                    buy_index = idx

        buy = buy_index > 0
        sell = sell_index > 0
        if low >= self._signal_line - gi:
            buy = False
        if high <= self._signal_line + gi:
            sell = False

        upper = grid[end]
        lower = grid[start]
        if close > upper or close < lower:
            buy = False
            sell = False
        if close < lower or close > upper:
            sell = False
            buy = False

        if buy and sell:
            buy = False
            sell = False
        else:
            cooldown_block = any(
                self._buy_history[i] or self._sell_history[i]
                for i in range(min(self.cooldown, len(self._buy_history)))
            )
            if cooldown_block and self.cooldown > 0:
                buy = False
                sell = False

        if buy:
            self._last_signal = 1
            self._last_signal_index = buy_index
        elif sell:
            self._last_signal = -1
            self._last_signal_index = sell_index

        if self.reset_on_lma_change and lma_changed and old_lma is not None:
            if lma < old_lma:
                self._signal_line = upper
            elif lma > old_lma:
                self._signal_line = lower
            else:
                self._signal_line = grid[self._last_signal_index]
        else:
            self._signal_line = grid[self._last_signal_index]

        self._buy_history.appendleft(buy)
        self._sell_history.appendleft(sell)
        return buy, sell, gi


class LazyElasticGridFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smooth_length: PositiveInt = 7
    laziness: PositiveFloat = 0.04
    grid_interval: PositiveFloat = 0.02
    grid_count: PositiveInt = 6
    elasticity_mintick_mult: PositiveFloat = 50.0
    cooldown: PositiveInt = 2
    use_extremes: bool = True
    max_pyramid_legs: PositiveInt = 4
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.166667
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.8


class LazyElasticGridFlip(Strategy):
    """Lazy elastic grid bot with partial leg entries.

    FMZ index 5258 (Adaptive-Grid-Trading-Strategy-with-Dynamic-Adjustment-Mechanism.md).
    Executable Pine: linreg-smoothed lazy MA anchors a six-grid array; high/low grid
    crosses add/reduce legs (pyramiding=4). ``order_fraction`` per leg mirrors Pine
    ``initial_capital/(grids/2)/2/open``. No backtest period in source — uses
    ``1-HOUR-LAST-EXTERNAL``. Elasticity step is ``price_increment * elasticity_mintick_mult``
    (Pine ``syminfo.mintick * iELSTX``). Orders follow Pine bar-close sequence (entry
    long, entry short, close long, close short) using projected net between submits.

    Managed runtime contract: each opening leg is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (filled gross plus reserved opening
    orders); the source leg counter bounds legs per side to ``max_pyramid_legs`` and
    ``order_fraction * max_pyramid_legs <= max_total_exposure_fraction`` is validated.
    Buy and sell grid signals are mutually exclusive, so a bar submits at most one
    order and never two opening legs. Leg reductions are reduce-only and capped at the
    actual position. The added ``stop_loss_pct`` loss exit (not in the source) closes
    the whole position when a completed bar breaches the percentage from the actual
    average entry price, latching (cancel open orders, keep closing reduce-only) until
    actually flat with nothing pending.

    2026-08-20: Fix SignalLine LMA-reset to compare against previous LMA, not self.
    2026-08-20: Enforce Pine ``pyramiding=4`` via leg counters; block fresh adds on orphan net.
    2026-08-20: Mintick-scaled elasticity; same-bar multi-submit like Pine ``process_orders_on_close``.
    2026-09-26: Strategy Refactor V3 managed per-leg sizing, stop_loss_pct loss exit,
    exit latch and reduce-only legs capped at the actual position.
    2026-11-05: Reject grid_count outside [1, 9] at construction; the fixed 9-line grid
    made grid_count >= 10 raise IndexError during warmup (EP-262).
    """

    def __init__(self, config: LazyElasticGridFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_pyramid_legs) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction * max_pyramid_legs exceeds exposure envelope")
        if not 1 <= config.grid_count <= MAX_GRID_COUNT:
            raise ValueError(f"grid_count must be in [1, {MAX_GRID_COUNT}]")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._engine = self._new_engine()
        self._long_legs = 0
        self._short_legs = 0
        self._exit_pending = False

    def _new_engine(self) -> _GridEngine:
        return _GridEngine(
            smooth_length=int(self.config.smooth_length),
            laziness=float(self.config.laziness),
            grid_interval=float(self.config.grid_interval),
            grid_count=int(self.config.grid_count),
            elasticity_abs=0.0,
            cooldown=int(self.config.cooldown),
            use_extremes=self.config.use_extremes,
            reset_on_lma_change=True,
        )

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
        self._engine.elasticity_abs = self._elasticity_step()

    def _elasticity_step(self) -> float:
        assert self.instrument is not None
        return self.instrument.price_increment.as_double() * float(
            self.config.elasticity_mintick_mult
        )

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._engine.update(
                open_=data.open.as_double(),
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy, sell, _ = self._engine.update(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        net = self._net_qty()
        in_position = net != 0.0
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=net > 0.0,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        self._apply_grid_orders(buy, sell, bar.close.as_double())

    def _apply_grid_orders(self, buy: bool, sell: bool, close: float) -> None:
        """Mirror Pine order: entry long, entry short, close long, close short."""
        max_legs = int(self.config.max_pyramid_legs)
        net = self._net_qty()
        leg_size = self._nominal_leg_qty(close)

        flat = self._is_effectively_flat(net, close)
        if net >= 0.0 and buy and self._long_legs < max_legs and (self._long_legs > 0 or flat):
            if self._submit(OrderSide.BUY, close):
                self._long_legs += 1
                self._short_legs = 0
                net += leg_size

        flat = self._is_effectively_flat(net, close)
        if net <= 0.0 and sell and self._short_legs < max_legs and (self._short_legs > 0 or flat):
            if self._submit(OrderSide.SELL, close):
                self._short_legs += 1
                self._long_legs = 0
                net -= leg_size

        if net > 0.0 and sell:
            if self._reduce(OrderSide.SELL, close):
                self._long_legs = max(0, self._long_legs - 1)
                net = max(0.0, net - leg_size)

        if net < 0.0 and buy:
            if self._reduce(OrderSide.BUY, close):
                self._short_legs = max(0, self._short_legs - 1)
                net = min(0.0, net + leg_size)

    def _nominal_leg_qty(self, price: float) -> float:
        """Budget leg quantity (no exposure gate) used for net projection and reductions."""
        assert self.instrument is not None
        c = self.config
        return c.initial_capital * c.leverage * c.order_fraction / (
            price * float(self.instrument.multiplier)
        )

    def _is_effectively_flat(self, net: float, price: float) -> bool:
        if abs(net) < 1e-12:
            return True
        return abs(net) < self._nominal_leg_qty(price) * 0.05

    def _net_qty(self) -> float:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return 0.0
        pos = positions[0]
        qty = float(pos.quantity)
        return qty if pos.is_long else -qty

    def _submit(self, side: OrderSide, price: float) -> bool:
        """Submit one opening grid leg through managed sizing."""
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

    def _reduce(self, side: OrderSide, price: float) -> bool:
        """Reduce one leg reduce-only, never more than the actual position."""
        assert self.instrument is not None
        raw = min(self._nominal_leg_qty(price), abs(self._net_qty()))
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return False
        if float(quantity) <= 0.0:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            ),
        )
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; leg counters restart at zero.
        """
        self._exit_pending = True
        self._long_legs = 0
        self._short_legs = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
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
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _qty(self, price: float):
        """Size one leg from the Runtime snapshot (filled gross plus reserved openings)."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._engine = self._new_engine()
        if self.instrument is not None:
            self._engine.elasticity_abs = self._elasticity_step()
        self._long_legs = 0
        self._short_legs = 0
        self._exit_pending = False
