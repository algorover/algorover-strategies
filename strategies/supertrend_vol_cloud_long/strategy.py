from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-vol-cloud-long"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class _VolSuperTrendLine:
    def __init__(self, atr_mult: float) -> None:
        self.atr_mult = atr_mult
        self.up_trend = 0.0
        self.down_trend = 0.0
        self.trend = 1
        self._ready = False

    def update(
        self,
        *,
        close: float,
        prev_close: float,
        hl2: float,
        atr: float,
        mult_dev: float,
    ) -> float | None:
        up_lev = hl2 - mult_dev * self.atr_mult * atr
        dn_lev = hl2 + mult_dev * self.atr_mult * atr
        if not self._ready:
            self.up_trend = up_lev
            self.down_trend = dn_lev
            self._ready = True
            prior_up = up_lev
            prior_down = dn_lev
        else:
            prior_up = self.up_trend
            prior_down = self.down_trend
            self.up_trend = max(up_lev, prior_up) if prev_close > prior_up else up_lev
            self.down_trend = min(dn_lev, prior_down) if prev_close < prior_down else dn_lev

        if close > prior_down:
            self.trend = 1
        elif close < prior_up:
            self.trend = -1
        return self.up_trend if self.trend == 1 else self.down_trend


class SupertrendVolCloudLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    multiplier: PositiveFloat = 3.0
    period: PositiveInt = 10
    self_adjusting: bool = False
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class SupertrendVolCloudLong(Strategy):
    """Double adaptive SuperTrend cloud breakout long strategy.

    FMZ index 3600 — 基于自适应超趋势通道的交易策略Adaptive-Supertrend-Channel-Trading-Strategy.md.
    Pine buys on close crossing either inner/outer SuperTrend while above the other line;
    closes when close falls below either line. Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.
    Review 2026-08-17: SelfAdjust stdev uses ``period`` closes (was period+2); exits process
    before the pending-order gate.

    Changelog 2026-09-26 (Strategy Refactor V3): opening orders go only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot
    (replacing the account-balance ``notional_fraction``). Exits latch reduce-only closes
    until actually flat with no pending orders; no entry on that path. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price; an unexpected short
    or a position without a strategy record is closed. ``on_stop`` cancels orders and
    closes reduce-only.
    """

    def __init__(self, config: SupertrendVolCloudLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(config.period, ma_type=MovingAverageType.WILDER)
        self._closes: deque[float] = deque(maxlen=int(config.period))
        self._line1 = _VolSuperTrendLine(1.0)
        self._line2 = _VolSuperTrendLine(2.0)
        self._prev_close: float | None = None
        self._prev_line1: float | None = None
        self._prev_line2: float | None = None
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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None:
            return
        buy, exit_long = signals
        close = bar.close.as_double()
        if exit_long and is_long:
            self._latch_exit(True)
            return
        if self._has_pending():
            return
        if buy and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        self._closes.append(close)
        self._atr.update_raw(high, low, close)
        period = int(self.config.period)
        if len(self._closes) < period or not self._atr.initialized:
            self._prev_close = close
            return None

        hl2 = (high + low) / 2.0
        dev = pstdev(self._closes)
        std_dev = (dev / close) * 100.0 + 1.0 if close > 0.0 else 1.0
        mult_dev = float(self.config.multiplier) * std_dev if self.config.self_adjusting else float(
            self.config.multiplier
        )
        prev_for_lines = prev_close if prev_close is not None else close
        line1 = self._line1.update(
            close=close,
            prev_close=prev_for_lines,
            hl2=hl2,
            atr=float(self._atr.value),
            mult_dev=mult_dev,
        )
        line2 = self._line2.update(
            close=close,
            prev_close=prev_for_lines,
            hl2=hl2,
            atr=float(self._atr.value),
            mult_dev=mult_dev,
        )
        if line1 is None or line2 is None or self._prev_line1 is None or self._prev_line2 is None:
            self._prev_close = close
            self._prev_line1 = line1
            self._prev_line2 = line2
            return None

        cross1 = crossed_over(prev_close or close, self._prev_line1, close, line1)
        cross2 = crossed_over(prev_close or close, self._prev_line2, close, line2)
        buy = (cross1 and close > line2) or (cross2 and close > line1)
        exit_long = close < line1 or close < line2
        self._prev_close = close
        self._prev_line1 = line1
        self._prev_line2 = line2
        if not trade:
            return (False, False)
        return buy, exit_long

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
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

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        return low * 100.0 <= entry * (100.0 - pct)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
