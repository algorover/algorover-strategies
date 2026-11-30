from __future__ import annotations

from collections import deque
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import VolumeWeightedAveragePrice
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vwap-bb-ema-golden-dip-long"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _bar_utc_date(bar: Bar) -> date:
    return datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()


class _BollingerBands:
    def __init__(self, length: int, std_dev: float) -> None:
        self._values: deque[float] = deque(maxlen=length)
        self._std_dev = std_dev
        self.upper: float | None = None
        self.lower: float | None = None

    def update(self, close: float) -> None:
        self._values.append(close)
        if len(self._values) < self._values.maxlen:
            self.upper = self.lower = None
            return
        basis = sum(self._values) / len(self._values)
        deviation = sqrt(sum((v - basis) ** 2 for v in self._values) / len(self._values))
        offset = self._std_dev * deviation
        self.upper = basis + offset
        self.lower = basis - offset

    @property
    def initialized(self) -> bool:
        return self.upper is not None and self.lower is not None


class VwapBbEmaGoldenDipLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema: PositiveInt = 50
    slow_ema: PositiveInt = 200
    bb_length: PositiveInt = 7
    bb_mult: PositiveFloat = 2.0
    dip_lookback: PositiveInt = 10
    max_legs: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.72


class VwapBbEmaGoldenDipLong(Strategy):
    """EMA golden cross with VWAP, BB dip entry, and upper-band exit.

    FMZ index 5598 (Golden-Cross-with-Bollinger-Bands-Momentum-Strategy.md).
    Long when ``ema50 > ema200``, ``close > open``, ``close > vwap``,
    ``close < upper BB``, and any of the prior ``10`` closes dipped below the
    current lower BB. Optional add when already long, ``close < avg`` and
    ``close > vwap`` (``pyramiding=2``). Exit on ``crossover(close, upper BB)``.
    Pine percent stop is commented out. Long-only. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Review 2026-08-21: upper-band exit must run before pending-order gate.

    Changelog 2026-09-26: Strategy Refactor V3. Each leg (at most ``max_legs``) is
    one managed capital-fraction order (legacy notional_fraction 0.3 of account
    balance -> leverage 1 x order_fraction 0.3 of initial capital) sized against the
    Runtime exposure snapshot; ``order_fraction x max_legs`` must fit the envelope.
    Added a percent loss exit from the actual average fill (``stop_loss_pct``) on
    completed bars with a reduce-only exit latch.
    """

    def __init__(self, config: VwapBbEmaGoldenDipLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction * config.max_legs > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_legs exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bb = _BollingerBands(int(config.bb_length), float(config.bb_mult))
        self._vwap = VolumeWeightedAveragePrice()
        self._session_date: date | None = None
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._close_history: deque[float] = deque(maxlen=int(config.dip_lookback) + 1)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._legs = 0
        self._exit_pending = False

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
        signals = self._advance(bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = not self.portfolio.is_flat(self.config.instrument_id)
        if is_long and not self._legs:
            # Restart with an open position: it holds at least one leg.
            self._legs = 1
        stop_hit = in_position and not self._exit_pending and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None:
            return
        if is_long and signals["exit_cross"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._legs = 0
            return
        if self._has_pending():
            return
        if signals["initial_entry"]:
            self._enter(close)
            self._legs = 1
        elif is_long and signals["add_entry"] and self._legs < int(self.config.max_legs):
            self._enter(close)
            self._legs += 1

    def _update_vwap(self, bar: Bar) -> None:
        bar_date = _bar_utc_date(bar)
        if self._session_date != bar_date:
            self._vwap.reset()
            self._session_date = bar_date
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        self._vwap.update_raw(bar.close.as_double(), bar.volume.as_double(), ts)

    def _price_dipped_bb(self) -> bool:
        if not self._bb.initialized or len(self._close_history) < 2:
            return False
        assert self._bb.lower is not None
        lower = self._bb.lower
        for prior_close in list(self._close_history)[:-1]:
            if prior_close < lower:
                return True
        return False

    def _avg_entry(self) -> float | None:
        cache = getattr(self, "cache", None)
        if cache is None:
            return None
        positions = cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        total_qty = 0.0
        weighted = 0.0
        for pos in positions:
            qty = pos.quantity.as_double()
            total_qty += qty
            weighted += float(pos.avg_px_open) * qty
        if total_qty <= 0.0:
            return None
        return weighted / total_qty

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_upper

        self._update_vwap(bar)
        self._bb.update(close)
        self._fast_ema = ema_next(self._fast_ema, close, int(self.config.fast_ema))
        self._slow_ema = ema_next(self._slow_ema, close, int(self.config.slow_ema))
        self._close_history.append(close)

        if (
            not self._bb.initialized
            or self._fast_ema is None
            or self._slow_ema is None
            or not self._vwap.initialized
            or self._vwap.value <= 0.0
        ):
            if self._bb.upper is not None:
                self._prev_close = close
                self._prev_upper = self._bb.upper
            return None

        assert self._bb.upper is not None
        vwap_val = float(self._vwap.value)
        trend_up = self._fast_ema > self._slow_ema
        base_long = (
            trend_up and close > open_ and close > vwap_val and close < self._bb.upper
        )
        dipped = self._price_dipped_bb()
        initial_entry = base_long and dipped
        avg_entry = self._avg_entry()
        add_entry = (
            avg_entry is not None
            and close < avg_entry
            and close > vwap_val
        )
        exit_cross = False
        if prev_close is not None and prev_upper is not None:
            exit_cross = _crossed_over(prev_close, prev_upper, close, self._bb.upper)

        self._prev_close = close
        self._prev_upper = self._bb.upper

        if not trade:
            return None
        is_long = False
        if trade:
            cache = getattr(self, "cache", None)
            if cache is not None:
                is_long = self.portfolio.is_net_long(self.config.instrument_id)
        return {
            "initial_entry": initial_entry and not is_long,
            "add_entry": add_entry,
            "exit_cross": exit_cross,
        }

    def _stop_hit(self, low: float) -> bool:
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
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._legs = 0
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

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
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
        self._bb = _BollingerBands(int(self.config.bb_length), float(self.config.bb_mult))
        self._vwap.reset()
        self._session_date = None
        self._fast_ema = None
        self._slow_ema = None
        self._close_history.clear()
        self._prev_close = None
        self._prev_upper = None
        self._legs = 0
        self._exit_pending = False
