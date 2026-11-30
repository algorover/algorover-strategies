from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "moonshot-triple-supertrend-ema-flip"


class _PineSupertrend:
    def __init__(self, period: int, factor: float) -> None:
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction = 0

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_supertrend is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.supertrend = lower_band if direction == -1 else upper_band
        self.direction = direction
        return self.supertrend

    def reset(self) -> None:
        self.__init__(self.period, self.factor)


class MoonshotTripleSupertrendEmaFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period_1: PositiveInt = 2
    factor_1: PositiveFloat = 1.0
    atr_period_2: PositiveInt = 2
    factor_2: PositiveFloat = 2.0
    atr_period_3: PositiveInt = 2
    factor_3: PositiveFloat = 3.0
    trend_ema_length: PositiveInt = 39
    long_stop_loss_pct: PositiveFloat = 0.01
    short_stop_loss_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MoonshotTripleSupertrendEmaFlip(Strategy):
    """Triple Supertrend plus trend EMA long/short with percent stops.

    FMZ index 4745 (Moonshot-Dual-Triangle-Breakout-Strategy.md). Executable Pine
    is three ``ta.supertrend`` lines filtered by a 233 EMA trend divider; article
    triangle wording is narrative only. Long when two or more Supertrends flip
    bullish under a green EMA regime; exit on bearish regime flip or partial
    Supertrend take-profit. Source ``period: 10m`` remapped to
    ``1-HOUR-LAST-EXTERNAL`` (Binance has no 10m); lengths scaled 10m→1h
    (10→2, 11→2, 12→2, 233→39).

    Changelog 2026-08-20: initial port; Pine ``and``/``or`` precedence preserved.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the 0.30
    account-balance notional fraction). An opposite regime flip closes reduce-only first
    and opens the new side only in ``on_position_closed`` once flat with nothing pending.
    The source 1% long/short stops are measured from the actual average entry
    (``avg_px_open``) on every completed bar, including after a restart; a net position
    without a strategy position record is closed. Stops latch until flat with nothing pending.
    """

    def __init__(self, config: MoonshotTripleSupertrendEmaFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("long_stop_loss_pct", "short_stop_loss_pct"):
            if not 0.001 <= float(getattr(config, name)) < 1.0:
                raise ValueError(f"{name} must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.trend_ema_length))
        self._st1 = _PineSupertrend(int(config.atr_period_1), float(config.factor_1))
        self._st2 = _PineSupertrend(int(config.atr_period_2), float(config.factor_2))
        self._st3 = _PineSupertrend(int(config.atr_period_3), float(config.factor_3))
        self._prev_bullish = False
        self._prev_bearish = False
        self._prev_extreme_bull = False
        self._prev_extreme_bear = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        open_long, open_short, exit_long, exit_short = signals
        close = bar.close.as_double()
        if (is_long and exit_long) or (is_short and exit_short):
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if open_long and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif open_short and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ema.update_raw(close)
        st1 = self._st1.update(high, low, close)
        st2 = self._st2.update(high, low, close)
        st3 = self._st3.update(high, low, close)
        if not self._ema.initialized or st1 is None or st2 is None or st3 is None:
            return None

        ema_val = float(self._ema.value)
        d1, d2, d3 = self._st1.direction, self._st2.direction, self._st3.direction
        general_up = st1 > ema_val and st2 > ema_val and st3 > ema_val
        general_down = st1 < ema_val and st2 < ema_val and st3 < ema_val

        bullish = (
            (d1 < 0 and d2 < 0)
            or (d1 < 0 and d3 < 0)
            or ((d2 < 0 and d3 < 0) and general_up)
        )
        bearish = (
            (d1 > 0 and d2 > 0)
            or (d1 > 0 and d3 > 0)
            or ((d2 > 0 and d3 > 0) and general_down)
        )
        extreme_bull = d1 < 0 and d2 < 0 and d3 < 0 and general_up
        extreme_bear = d1 > 0 and d2 > 0 and d3 > 0 and general_down

        tp10_long = (
            (general_up and self._prev_bullish) or (general_up and self._prev_extreme_bull)
        ) and (d1 > 0 or d2 > 0 or d3 > 0)
        tp10_short = (
            (general_down and self._prev_bearish) or (general_down and self._prev_extreme_bear)
        ) and (d1 < 0 or d2 < 0 or d3 < 0)

        open_long = (
            (bullish and not self._prev_bullish) or (extreme_bull and not self._prev_extreme_bull)
        ) and general_up
        open_short = (
            (bearish and not self._prev_bearish) or (extreme_bear and not self._prev_extreme_bear)
        ) and general_down
        exit_long = (extreme_bear and not self._prev_extreme_bear) or (
            bearish and not self._prev_bearish
        ) or tp10_long
        exit_short = (extreme_bull and not self._prev_extreme_bull) or (
            bullish and not self._prev_bullish
        ) or tp10_short

        self._prev_bullish = bullish
        self._prev_bearish = bearish
        self._prev_extreme_bull = extreme_bull
        self._prev_extreme_bear = extreme_bear

        if not trade:
            return None
        return open_long, open_short, exit_long, exit_short





    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source percent stops, measured from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if is_long:
            pct = float(self.config.long_stop_loss_pct) * 100.0
            return low * 100.0 <= entry * (100.0 - pct)
        pct = float(self.config.short_stop_loss_pct) * 100.0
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._st1.reset()
        self._st2.reset()
        self._st3.reset()
        self._prev_bullish = False
        self._prev_bearish = False
        self._prev_extreme_bull = False
        self._prev_extreme_bear = False
        self._exit_pending = False
        self._deferred_entry = None
