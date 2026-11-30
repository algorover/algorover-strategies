from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.indicators import MovingAverageType, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _SmaDeque:
    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        return sum(self._values) / len(self._values)


STRATEGY_SLUG = "mtf-stoch-smooth-trail-flip"


class MtfStochSmoothTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 11
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    upper_line: PositiveFloat = 80.0
    lower_line: PositiveFloat = 20.0
    mid_line: PositiveFloat = 50.0
    trail_pct: PositiveFloat = 0.02
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.41


class MtfStochSmoothTrailFlip(Strategy):
    """Dual-smooth stochastic MTF filter with trailing exits.

    FMZ index 4103 (Multi-Timeframe-Stochastic-Strategy.md). Executable Pine ``period: 1d``.
    ``mtfK = sma(stoch, smoothK*3)`` and ``mtfD = sma(k, smoothD*3)`` on chart bars (no
    ``request.security``). Long on ``crossover(mtfK,50)`` with K momentum filters; short
    on ``crossunder(mtfD,50)`` symmetric. Exit long when ``mtfD`` crosses under 80 with
    percent trail; exit short when ``mtfK`` crosses over 20. Pine ``trail_points=50`` →
    ``trail_pct``. Source TF 1d → ``1-DAY-LAST-EXTERNAL``.
    2026-08-18 review: ``d = sma(k, smoothD)`` is a second smooth on ``k``, not the
    built-in Stochastics D line (which equals ``k`` when slowing is 1).

    Managed runtime contract (Strategy Refactor V3): opening orders go only through the
    shared capital-fraction decision with the Runtime exposure snapshot and only from flat
    with nothing pending. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed daily bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending; no entry on that path. A position without a strategy position record (for
    example after a restart, when the in-memory trail is lost) is closed.
    """

    def __init__(self, config: MtfStochSmoothTrailFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.trail_pct < 1.0:
            raise ValueError("trail_pct must be at least 0.001 and below 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._stoch = Stochastics(
            int(config.stoch_length),
            int(config.smooth_d),
            1,
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._k_smooth = _SmaDeque(int(config.smooth_k))
        self._d_smooth = _SmaDeque(int(config.smooth_d))
        self._mtf_k_smooth = _SmaDeque(int(config.smooth_k) * 3)
        self._mtf_d_smooth = _SmaDeque(int(config.smooth_d) * 3)
        self._prev_k: float | None = None
        self._prev_mtf_k: float | None = None
        self._prev_mtf_d: float | None = None
        self._k = 0.0
        self._d = 0.0
        self._mtf_k = 0.0
        self._mtf_d = 0.0
        self._trail_active = False
        self._trail_extreme = 0.0
        self._trail_stop = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        # Indicators advance every bar; the source trail check does not depend on them.
        long_sig, short_sig, exit_long, exit_short = self._advance(bar, trade=True)
        if self._risk_exit(bar):
            self._clear_trail()
            return
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long or is_short:
            if self._manage_exit(long=is_long, high=high, low=low, close=close):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_trail()
                is_long = is_short = False

        if self._has_pending():
            return

        if is_long and exit_long:
            self._trail_active = True
            self._trail_extreme = high
            self._trail_stop = close * (1.0 - float(self.config.trail_pct))
        elif is_short and exit_short:
            self._trail_active = True
            self._trail_extreme = low
            self._trail_stop = close * (1.0 + float(self.config.trail_pct))

        if not is_long and not is_short:
            if long_sig:
                self._enter(OrderSide.BUY, close)
            elif short_sig:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._stoch.update_raw(high, low, close)
        long_sig = short_sig = exit_long = exit_short = False
        if not self._stoch.initialized:
            return long_sig, short_sig, exit_long, exit_short

        raw_k = float(self._stoch.value_k)
        k_val = self._k_smooth.update(raw_k)
        mtf_k_val = self._mtf_k_smooth.update(raw_k)
        if k_val is None or mtf_k_val is None:
            return long_sig, short_sig, exit_long, exit_short
        d_val = self._d_smooth.update(k_val)
        if d_val is None:
            return long_sig, short_sig, exit_long, exit_short
        self._k = k_val
        self._d = d_val
        self._mtf_k = mtf_k_val
        mtf_d_val = self._mtf_d_smooth.update(k_val)
        if mtf_d_val is None:
            return long_sig, short_sig, exit_long, exit_short
        self._mtf_d = mtf_d_val

        if trade and self._prev_k is not None and self._prev_mtf_k is not None and self._prev_mtf_d is not None:
            mid = float(self.config.mid_line)
            prev_k = self._prev_k
            k_chg = self._k - prev_k
            cross_mtf_k_up = self._prev_mtf_k <= mid < self._mtf_k
            cross_mtf_d_dn = self._prev_mtf_d >= mid > self._mtf_d
            long_sig = cross_mtf_k_up and self._k > mid and k_chg > 0.0 and self._k > self._d and self._mtf_k > self._mtf_d
            short_sig = cross_mtf_d_dn and self._k < mid and k_chg < 0.0 and self._k < self._d and self._mtf_k < self._mtf_d
            upper = float(self.config.upper_line)
            lower = float(self.config.lower_line)
            exit_long = self._prev_mtf_d >= upper > self._mtf_d
            exit_short = self._prev_mtf_k <= lower < self._mtf_k

        self._prev_k = self._k
        self._prev_mtf_k = self._mtf_k
        self._prev_mtf_d = self._mtf_d
        return long_sig, short_sig, exit_long, exit_short

    def _manage_exit(self, *, long: bool, high: float, low: float, close: float) -> bool:
        if not self._trail_active:
            return False
        trail_pct = float(self.config.trail_pct)
        if long:
            self._trail_extreme = max(self._trail_extreme, high)
            trail_stop = self._trail_extreme * (1.0 - trail_pct)
            self._trail_stop = max(self._trail_stop, trail_stop)
            return low <= self._trail_stop
        self._trail_extreme = min(self._trail_extreme, low)
        trail_stop = self._trail_extreme * (1.0 + trail_pct)
        self._trail_stop = min(self._trail_stop, trail_stop) if self._trail_stop > 0.0 else trail_stop
        return high >= self._trail_stop

    def _clear_trail(self) -> None:
        self._trail_active = False
        self._trail_extreme = 0.0
        self._trail_stop = 0.0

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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._clear_trail()
