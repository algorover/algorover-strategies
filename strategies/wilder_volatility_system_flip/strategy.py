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


STRATEGY_SLUG = "wilder-volatility-system-flip"


class WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class WilderVolatilitySystemFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 9
    arc_factor: PositiveFloat = 1.8
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class WilderVolatilitySystemFlip(Strategy):
    """Wilder volatility system SAR crossover reversal flip.

    FMZ index 5543 (通道突破反转交易策略Volatility-Breakout-Reversal-Trading-Strategy.md).
    Executable Pine: ``Arc = atr(9) * 1.8``; ``SarLo = highest(close, 9) - Arc``;
    ``SarHi = lowest(close, 9) + Arc``; long on ``crossover(close, SarHi[1])`` when
    not already in long; short on ``crossunder(close, SarLo[1])`` when not already
    in short; reversal ``strategy.entry`` on opposite signal. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` replaces Pine percent-of-equity sizing.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot. A reversal closes the open position
    reduce-only first and opens only in ``on_position_closed`` once flat with no pending
    orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price (``avg_px_open``), then latches (cancel open orders, keep closing) until
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: WilderVolatilitySystemFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.atr_length)
        self._atr = WilderAtr(length)
        self._closes: deque[float] = deque(maxlen=length)
        self._sar_hi_history: deque[float] = deque(maxlen=3)
        self._sar_lo_history: deque[float] = deque(maxlen=3)
        self._prev_close: float | None = None
        self._in_long = False
        self._in_short = False
        self._prev_enter_long = False
        self._prev_enter_short = False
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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = (
            in_position
            and not self._exit_pending
            and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        enter_long, enter_short = signals
        if enter_long and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif enter_short and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        else:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, compared scaled by 100."""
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close

        self._atr.update(high, low, close)
        self._closes.append(close)
        length = int(self.config.atr_length)
        if self._atr.value is None or len(self._closes) < length:
            self._prev_close = close
            return None

        arc = float(self._atr.value) * float(self.config.arc_factor)
        highest_close = max(self._closes)
        lowest_close = min(self._closes)
        sar_hi = lowest_close + arc
        sar_lo = highest_close - arc

        enter_long = False
        enter_short = False
        if len(self._sar_hi_history) >= 2 and prev_close is not None:
            sar_hi_lag1 = self._sar_hi_history[-1]
            sar_hi_lag2 = self._sar_hi_history[-2]
            enter_long = (
                self.config.allow_long
                and not self._in_long
                and prev_close <= sar_hi_lag2
                and close > sar_hi_lag1
            )
        if len(self._sar_lo_history) >= 2 and prev_close is not None:
            sar_lo_lag1 = self._sar_lo_history[-1]
            sar_lo_lag2 = self._sar_lo_history[-2]
            enter_short = (
                self.config.allow_short
                and not self._in_short
                and prev_close >= sar_lo_lag2
                and close < sar_lo_lag1
            )

        self._in_long = (self._in_long and not self._prev_enter_short) or (
            self._prev_enter_long and self.config.allow_long
        )
        self._in_short = (self._in_short and not self._prev_enter_long) or (
            self._prev_enter_short and self.config.allow_short
        )
        self._prev_enter_long = enter_long
        self._prev_enter_short = enter_short
        self._sar_hi_history.append(sar_hi)
        self._sar_lo_history.append(sar_lo)
        self._prev_close = close

        if not trade:
            return None
        return enter_long, enter_short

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._atr.reset()
        self._closes.clear()
        self._sar_hi_history.clear()
        self._sar_lo_history.clear()
        self._prev_close = None
        self._in_long = False
        self._in_short = False
        self._prev_enter_long = False
        self._prev_enter_short = False
