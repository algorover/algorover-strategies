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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-ma-pyramid-progressive-tp-long"


def stop_loss_hit(avg_entry: float | None, low: float, pct: float) -> bool:
    """Long percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    return low * 100.0 <= avg_entry * (100.0 - pct)


class _Rma:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self.value = src
            return None
        self.value = ((self._length - 1) * self.value + src) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None


class RsiMaPyramidProgressiveTpLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 100
    rsi_length: PositiveInt = 14
    rsi_oversold: PositiveFloat = 29.0
    layer2_pct: PositiveFloat = 2.0
    layer3_pct: PositiveFloat = 3.0
    layer4_pct: PositiveFloat = 5.0
    layer5_pct: PositiveFloat = 10.0
    layer6_pct: PositiveFloat = 16.0
    layer7_pct: PositiveFloat = 25.0
    layer8_pct: PositiveFloat = 40.0
    per_position_tp_pct: PositiveFloat = 3.0
    overall_tp_pct: PositiveFloat = 4.0
    tp_progression_pct: PositiveFloat = 12.0
    entry_affects_tp: bool = True
    max_pyramid_legs: PositiveInt = 8
    stop_loss_pct: PositiveFloat = 45.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.12
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RsiMaPyramidProgressiveTpLong(Strategy):
    """RSI oversold pyramid long with progressive take-profit limit.

    FMZ index 5314 (调整形跌吸纳策略Progressive-Take-Profit-Strategy.md). Pine first
    long on ``crossover(rsi, 29)`` with ``close < sma(100)``; up to eight equal
    legs at drawdown layer prices; per-leg limit TP and a progressive aggregate TP
    line (``endVal``) per source formulas. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-21: block first/pyramid adds on orphan net and enforce
    ``max_pyramid_legs`` via ``_can_add_leg``.

    Changelog 2026-09-26: Strategy Refactor V3. Each leg is one managed
    ``order_fraction`` of ``initial_capital x leverage`` (replacing the account-balance
    ``portfolio_pct``) sized through the shared capital-fraction decision with the
    Runtime exposure snapshot. Legs are added across bars only with nothing pending,
    so the snapshot counts every earlier leg, and ``order_fraction x max_pyramid_legs``
    must fit the envelope. Added ``stop_loss_pct`` loss exit from the actual average
    fill on completed bar lows, set beyond the deepest source layer; it (or a position
    without an average entry, e.g. after a restart) cancels open orders and latches
    reduce-only closes until flat.
    """

    def __init__(self, config: RsiMaPyramidProgressiveTpLongConfig) -> None:
        super().__init__(config)
        legs = int(config.max_pyramid_legs)
        if legs != 8:
            raise ValueError("max_pyramid_legs must be 8 for this Pine port")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * legs > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_pyramid_legs exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        ma_len = int(config.ma_length)
        self._closes: deque[float] = deque(maxlen=ma_len)
        self._rsi_up = _Rma(int(config.rsi_length))
        self._rsi_down = _Rma(int(config.rsi_length))
        self._prev_rsi: float | None = None
        self._prev_close: float | None = None
        self._layer_prices = [0.0] * legs
        self._open_legs = 0
        self._end_val = 0.0
        self._prev_tp_limit = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        legs_at_start = self._open_legs
        if not is_long:
            self._open_legs = 0
            self._end_val = 0.0
            self._prev_tp_limit = 0.0

        state = self._advance(bar, trade=True)
        if self._exit_pending or (is_long and self._stop_required(bar)):
            self._reset_layers()
            if self._latch_exit(is_long):
                return
            is_long = False
        if state is None:
            return

        if is_long and self._open_legs > 0:
            avg = self._avg_entry()
            if avg > 0.0:
                tp_limit = avg * (1.0 + float(self.config.overall_tp_pct) / 100.0)
                if self._open_legs == 1 and self._end_val <= 0.0:
                    self._end_val = tp_limit
                elif (
                    self.config.entry_affects_tp
                    and self._open_legs > legs_at_start
                    and self._prev_tp_limit > 0.0
                ):
                    self._end_val -= self._prev_tp_limit - tp_limit
                self._prev_tp_limit = tp_limit
                tpn = self._end_val
                per_tp = float(self.config.per_position_tp_pct) / 100.0
                if close >= tpn:
                    if not self._has_pending():
                        self.close_all_positions(self.config.instrument_id, reduce_only=True)
                        self._reset_layers()
                    return
                for index in range(self._open_legs):
                    layer = self._layer_prices[index]
                    if layer <= 0.0:
                        continue
                    target = layer + close * per_tp if close < tpn else tpn
                    if high >= target:
                        self._close_one_leg(index)
                        deduction = (
                            float(self.config.tp_progression_pct)
                            / 100.0
                            * layer
                            / 100.0
                            * float(self.config.per_position_tp_pct)
                        )
                        self._end_val -= deduction
                        break

        if state["first_entry"] and self._can_add_leg(is_long=is_long, first=True):
            if self._enter(close):
                self._set_layers(close)
                self._open_legs = 1
            return

        if self._has_pending():
            return

        if is_long and self._can_add_leg(is_long=True):
            target_layer = self._layer_prices[self._open_legs]
            if target_layer > 0.0 and low <= target_layer:
                prev_limit = self._avg_entry()
                if prev_limit > 0.0:
                    self._prev_tp_limit = prev_limit * (
                        1.0 + float(self.config.overall_tp_pct) / 100.0
                    )
                if not self._enter(close):
                    return
                self._open_legs += 1
                avg = self._avg_entry()
                if avg > 0.0 and self.config.entry_affects_tp and self._prev_tp_limit > 0.0:
                    new_limit = avg * (1.0 + float(self.config.overall_tp_pct) / 100.0)
                    self._end_val -= self._prev_tp_limit - new_limit
                    self._prev_tp_limit = new_limit

    def _set_layers(self, anchor: float) -> None:
        self._layer_prices[0] = anchor
        layers = (
            float(self.config.layer2_pct),
            float(self.config.layer3_pct),
            float(self.config.layer4_pct),
            float(self.config.layer5_pct),
            float(self.config.layer6_pct),
            float(self.config.layer7_pct),
            float(self.config.layer8_pct),
        )
        for index, pct in enumerate(layers, start=1):
            self._layer_prices[index] = anchor - anchor * pct / 100.0

    def _reset_layers(self) -> None:
        self._layer_prices = [0.0] * int(self.config.max_pyramid_legs)
        self._open_legs = 0
        self._end_val = 0.0
        self._prev_tp_limit = 0.0

    def _sma(self) -> float | None:
        ma_len = int(self.config.ma_length)
        if len(self._closes) < ma_len:
            return None
        return sum(self._closes) / ma_len

    def _rsi(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        up = max(change, 0.0)
        down = max(-change, 0.0)
        up_val = self._rsi_up.update(up)
        down_val = self._rsi_down.update(down)
        if up_val is None or down_val is None or self._rsi_down.value is None:
            return None
        if self._rsi_down.value == 0.0:
            return 100.0 if self._rsi_up.value and self._rsi_up.value > 0 else 0.0
        return 100.0 - (100.0 / (1.0 + self._rsi_up.value / self._rsi_down.value))

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        rsi = self._rsi(close)
        sma = self._sma()
        if rsi is None or sma is None:
            return None
        first_entry = False
        if trade and self._prev_rsi is not None and self._open_legs == 0:
            oversold = float(self.config.rsi_oversold)
            first_entry = self._prev_rsi <= oversold < rsi and close < sma
        self._prev_rsi = rsi
        if not trade:
            return None
        return {"first_entry": first_entry}

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

    def _close_one_leg(self, leg_index: int) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        pos = positions[0]
        legs = max(self._open_legs, 1)
        raw_qty = float(pos.quantity) / legs
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(raw_qty, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )
        self._open_legs = max(0, self._open_legs - 1)
        if self._open_legs == 0:
            self._reset_layers()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _can_add_leg(self, *, is_long: bool, first: bool = False) -> bool:
        if self._has_pending():
            return False
        if self._open_legs >= int(self.config.max_pyramid_legs):
            return False
        if is_long and self._open_legs == 0:
            return False
        if first and is_long:
            return False
        return True

    def _stop_required(self, bar: Bar) -> bool:
        avg = self._avg_entry()
        return stop_loss_hit(
            avg if avg > 0.0 else None, bar.low.as_double(), float(self.config.stop_loss_pct),
        )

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

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """Size one leg from the Runtime snapshot; earlier legs are filled gross exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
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
        self._closes.clear()
        self._rsi_up.reset()
        self._rsi_down.reset()
        self._prev_rsi = None
        self._prev_close = None
        self._reset_layers()
        self._exit_pending = False
