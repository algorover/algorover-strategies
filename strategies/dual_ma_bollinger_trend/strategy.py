from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ma-bollinger-trend"


def crossed_over(previous: float, current: float, level: float) -> bool:
    """Return whether a series crossed strictly above a fixed level."""
    return previous <= level and current > level


def crossed_under(previous: float, current: float, level: float) -> bool:
    """Return whether a series crossed strictly below a fixed level."""
    return previous >= level and current < level


def stop_loss_breached(
    *, side: int, high: float, low: float, average_entry: float, stop_loss_pct: float,
) -> bool:
    """Return whether a completed bar traded through the percent stop (scaled by 100)."""
    if side > 0:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side < 0:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


class DualMaBollingerTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration; the legacy fixed ``order_quantity`` became managed sizing.

    The default ``order_fraction`` reproduces 1.0 BTC at the 2026-05-22..2026-08-19
    median BTCUSDT daily close (63924.6) with 100000 initial capital at 1x.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_oversold: PositiveFloat = 30.0
    rsi_overbought: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.768


class DualMaBollingerTrend(Strategy):
    """Trade one-hour RSI reversals outside Bollinger Bands.

    FMZ strategy 442546 buys when RSI crosses above the oversold threshold while
    close is below the lower band. It sells when RSI crosses below the overbought
    threshold while close is above the upper band. The plotted 20/50-period
    moving averages and 50-period regression line do not participate in signals.
    The source submits fixed-size netting orders and defines no stop or
    take-profit. Under managed sizing this port holds one position: a signal
    opens from flat through managed sizing, an opposite signal closes the
    actual position reduce-only (the source's one-unit order flattened a
    one-unit position), and a same-side signal while positioned is ignored.
    A percent stop from the actual average fill is added as the loss exit.
    """

    def __init__(self, config: DualMaBollingerTrendConfig) -> None:
        super().__init__(config)
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.rsi_overbought >= 100.0:
            raise ValueError("rsi_overbought must be less than 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._previous_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._previous_rsi: float | None = None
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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar.close.as_double())
        side = self._current_side()
        if self._exit_pending or self._stop_breached(bar, side):
            self._latch_risk_exit(side)
            return
        if signals is None or self._has_pending():
            return
        target = 1 if signals["buy"] else -1 if signals["sell"] else 0
        if target == 0 or target == side:
            return
        if side != 0:
            # Opposite signal: the source's one-unit order flattened the position.
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit(OrderSide.BUY if target == 1 else OrderSide.SELL, bar.close.as_double())

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _stop_breached(self, bar: Bar, side: int) -> bool:
        if side == 0:
            return False
        average = self._average_entry()
        if average is None:
            return False
        return stop_loss_breached(
            side=side,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            average_entry=average,
            stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _latch_risk_exit(self, side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _advance(self, close: float) -> dict[str, bool] | None:
        """Advance all signal state and return the current directional flags."""
        rsi = self._next_rsi(close)
        self._closes.append(close)
        if rsi is None or len(self._closes) < int(self.config.bb_length):
            if rsi is not None:
                self._previous_rsi = rsi
            return None

        window = list(self._closes)
        basis = sum(window) / len(window)
        variance = sum((value - basis) ** 2 for value in window) / len(window)
        deviation = sqrt(variance)
        lower = basis - float(self.config.bb_mult) * deviation
        upper = basis + float(self.config.bb_mult) * deviation

        previous_rsi = self._previous_rsi
        self._previous_rsi = rsi
        if previous_rsi is None:
            return {"buy": False, "sell": False}
        return {
            "buy": crossed_over(previous_rsi, rsi, float(self.config.rsi_oversold))
            and close < lower,
            "sell": crossed_under(previous_rsi, rsi, float(self.config.rsi_overbought))
            and close > upper,
        }

    def _next_rsi(self, close: float) -> float | None:
        """Calculate Pine-compatible Wilder RSI from successive closes."""
        previous_close = self._previous_close
        self._previous_close = close
        if previous_close is None:
            return None
        change = close - previous_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        length = int(self.config.rsi_length)

        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < length:
                return None
            self._average_gain = sum(self._seed_gains) / length
            self._average_loss = sum(self._seed_losses) / length
        else:
            self._average_gain = (self._average_gain * (length - 1) + gain) / length
            self._average_loss = (self._average_loss * (length - 1) + loss) / length

        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 50.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit(self, side: OrderSide, price: float) -> None:
        """Submit one managed opening order from a flat account."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=False,
            ),
        )

    def _quantity(self, price: float):
        """Size one opening from config budget, capped by the Runtime exposure snapshot."""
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._previous_close = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self._previous_rsi = None
        self._exit_pending = False
