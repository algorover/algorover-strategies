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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "equity-curve-cmo-supertrend-entry"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _PineSupertrend:
    """Pine v5 ta.supertrend(factor, atrPeriod)."""

    def __init__(self, period: int, factor: float) -> None:
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float | None, int | None]:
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
                return None, None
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
        self.direction = direction
        self.supertrend = lower_band if direction == -1 else upper_band
        return self.supertrend, direction

    def reset(self) -> None:
        self.__init__(self.period, self.factor)


def _size_multiplier(config, equity_downtrend: bool) -> float:
    """Bounded equity-curve multiplier on ``order_fraction`` (1.0 outside a downtrend)."""
    if not equity_downtrend or not config.use_equity_curve_sizing:
        return 1.0
    adjust = float(config.equity_adjust_pct) / 100.0
    if config.reduce_size_on_downtrend:
        return 1.0 - adjust
    return 1.0 + adjust


def _max_size_multiplier(config) -> float:
    if not config.use_equity_curve_sizing or config.reduce_size_on_downtrend:
        return 1.0
    return 1.0 + float(config.equity_adjust_pct) / 100.0


def _stop_hit(average: float | None, *, long: bool, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed."""
    if average is None or average <= 0.0:
        return True
    if long:
        return low * 100.0 <= average * (100.0 - pct)
    return high * 100.0 >= average * (100.0 + pct)


class EquityCurveCmoSupertrendEntryConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_equity_curve_sizing: bool = True
    equity_seed_fraction: PositiveFloat = 0.10
    slow_equity_length: PositiveInt = 25
    fast_equity_length: PositiveInt = 9
    use_fast_slow_equity: bool = True
    reduce_size_on_downtrend: bool = True
    equity_adjust_pct: PositiveInt = 50
    cmo_length: PositiveInt = 9
    cmo_signal_length: PositiveInt = 10
    supertrend_atr_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    momentum_length: PositiveInt = 12
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class EquityCurveCmoSupertrendEntry(Strategy):
    """CMO/SuperTrend/momentum entries with equity-curve size scaling.

    FMZ index 3606 (Dynamic-Position-Sizing-Strategy-Based-on-Equity-Curve.md).
    Bar entries: CMO cross its SMA plus momentum and SuperTrend filters. Equity-curve
    filter scales ``order_fraction`` down when fast equity SMA is below slow (Pine
    default reduce 50%). Strategy-local equity (``initial_capital`` plus this strategy's
    realized PnL) approximates ``strategy.equity``; seed floor uses
    ``equity_seed_fraction`` of ``initial_capital``. Source ``period: 3m`` →
    ``3-MINUTE-LAST-EXTERNAL`` (Binance lists 3m). Lengths stay at Pine literals
    (slow/fast equity SMA 25/9, CMO 9/10, SuperTrend ATR 10, momentum 12).

    Managed runtime contract: one netting position sized by the shared capital-fraction
    decision against the Runtime exposure snapshot, with the equity-curve factor passed
    as a bounded ``strategy_size_multiplier``. No account balance is read. A reversal
    closes reduce-only first and opens only once flat with no working orders (dropped at
    the next bar). A migration-added ``stop_loss_pct`` stop from the actual average fill,
    checked on completed bars, cancels orders and latches reduce-only closes until flat.

    Changelog:
    - 2026-08-17: restore 3-minute bars (was wrongly remapped to 1-hour as if 3m were
      unsupported) and undo the 3m→1h C1 length rescale.
    """

    def __init__(self, config: EquityCurveCmoSupertrendEntryConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.reduce_size_on_downtrend and config.equity_adjust_pct >= 100:
            raise ValueError("equity_adjust_pct must be below 100 when reducing size")
        if config.equity_adjust_pct > 100:
            raise ValueError("equity_adjust_pct must be <= 100")
        if config.order_fraction * _max_size_multiplier(config) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x maximum equity multiplier exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct <= 99.0:
            raise ValueError("stop_loss_pct must be in [0.1, 99]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._supertrend = _PineSupertrend(
            int(config.supertrend_atr_period),
            float(config.supertrend_factor),
        )
        self._cmo_gains: deque[float] = deque(maxlen=int(config.cmo_length))
        self._cmo_losses: deque[float] = deque(maxlen=int(config.cmo_length))
        self._cmo_history: deque[float] = deque(maxlen=int(config.cmo_signal_length))
        self._equity_slow: deque[float] = deque(maxlen=int(config.slow_equity_length))
        self._equity_fast: deque[float] = deque(maxlen=int(config.fast_equity_length))
        self._prev_cmo: float | None = None
        self._prev_cmo_signal: float | None = None
        self._seed_equity: float | None = None
        self._prev_mom0: float | None = None
        self._equity_downtrend = False
        self._realized_pnl = 0.0
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float] | None = None
        mom_len = int(config.momentum_length)
        cmo_len = int(config.cmo_length)
        self._closes = deque(maxlen=max(mom_len, cmo_len) + 2)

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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (
            in_position
            and _stop_hit(
                self._average_fill(),
                long=is_long,
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                pct=float(self.config.stop_loss_pct),
            )
        ):
            # No entry on the exit path, even once the latch releases.
            self._run_exit_latch(in_position)
            return
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._pending_reversal = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        st_line, direction = self._supertrend.update(high, low, close)
        if direction is None or st_line is None:
            return None

        prev_close = self._closes[-1] if self._closes else None
        self._closes.append(close)
        if prev_close is None:
            return None

        mom_len = int(self.config.momentum_length)
        if len(self._closes) <= mom_len:
            return None
        mom0 = close - self._closes[-mom_len - 1]
        mom1 = mom0 - self._prev_mom0 if self._prev_mom0 is not None else None
        self._prev_mom0 = mom0
        if mom1 is None:
            return None

        change = close - prev_close
        self._cmo_gains.append(max(change, 0.0))
        self._cmo_losses.append(max(-change, 0.0))
        if len(self._cmo_gains) < int(self.config.cmo_length):
            return None
        gains = sum(self._cmo_gains)
        losses = sum(self._cmo_losses)
        denom = gains + losses
        cmo = 100.0 * (gains - losses) / denom if denom else 0.0
        self._cmo_history.append(cmo)
        if len(self._cmo_history) < int(self.config.cmo_signal_length):
            return None
        cmo_signal = sum(self._cmo_history) / len(self._cmo_history)

        equity = self._strategy_equity()
        if self._seed_equity is None:
            self._seed_equity = float(self.config.initial_capital) * float(
                self.config.equity_seed_fraction
            )
        seeded = max(equity, self._seed_equity)
        self._equity_slow.append(seeded)
        self._equity_fast.append(seeded)
        if (
            len(self._equity_slow) < int(self.config.slow_equity_length)
            or len(self._equity_fast) < int(self.config.fast_equity_length)
        ):
            return None
        slow_avg = sum(self._equity_slow) / len(self._equity_slow)
        fast_avg = sum(self._equity_fast) / len(self._equity_fast)
        equity_downtrend = (
            fast_avg < slow_avg
            if self.config.use_fast_slow_equity
            else equity < slow_avg
        )

        stup = st_line if direction < 0 else None
        stdown = st_line if direction >= 0 else None
        long_cross = (
            self._prev_cmo is not None
            and self._prev_cmo_signal is not None
            and crossed_over(self._prev_cmo, self._prev_cmo_signal, cmo, cmo_signal)
        )
        short_cross = (
            self._prev_cmo is not None
            and self._prev_cmo_signal is not None
            and crossed_under(self._prev_cmo, self._prev_cmo_signal, cmo, cmo_signal)
        )
        self._prev_cmo = cmo
        self._prev_cmo_signal = cmo_signal

        long_sig = (
            long_cross
            and mom0 > 0.0
            and mom1 > 0.0
            and stup is not None
            and close > stup
        )
        short_sig = (
            short_cross
            and mom0 < 0.0
            and mom1 < 0.0
            and stdown is not None
            and close < stdown
        )
        if trade and (long_sig or short_sig):
            self._equity_downtrend = equity_downtrend
        if not trade:
            return None
        return long_sig, short_sig

    def _strategy_equity(self) -> float:
        """Strategy-local equity: initial capital plus this strategy's realized PnL."""
        return float(self.config.initial_capital) + self._realized_pnl

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _run_exit_latch(self, in_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        realized = getattr(event, "realized_pnl", None)
        if realized is not None:
            self._realized_pnl += float(realized.as_double())
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
                strategy_size_multiplier=_size_multiplier(
                    c, getattr(self, "_equity_downtrend", False),
                ),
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._supertrend.reset()
        self._closes.clear()
        self._cmo_gains.clear()
        self._cmo_losses.clear()
        self._cmo_history.clear()
        self._equity_slow.clear()
        self._equity_fast.clear()
        self._prev_cmo = None
        self._prev_cmo_signal = None
        self._seed_equity = None
        self._prev_mom0 = None
        self._equity_downtrend = False
        self._realized_pnl = 0.0
        self._exit_pending = False
        self._pending_reversal = None
