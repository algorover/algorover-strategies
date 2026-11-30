from __future__ import annotations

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


class _WilderRsi:
    """Pine-compatible RSI on 0–100 scale."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._previous: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, source: float) -> None:
        if self._previous is None:
            self._previous = source
            return
        change = source - self._previous
        self._previous = source
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None or self._avg_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                return
            self._avg_gain = sum(self._seed_gains) / self.period
            self._avg_loss = sum(self._seed_losses) / self.period
        else:
            self._avg_gain = ((self.period - 1) * self._avg_gain + gain) / self.period
            self._avg_loss = ((self.period - 1) * self._avg_loss + loss) / self.period
        if self._avg_loss == 0.0:
            self.value = 100.0 if self._avg_gain > 0.0 else 50.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)

    def reset(self) -> None:
        self.value = None
        self._previous = None
        self._avg_gain = None
        self._avg_loss = None
        self._seed_gains.clear()
        self._seed_losses.clear()


STRATEGY_SLUG = "ema-rsi-drawdown-bracket-long"


class EmaRsiDrawdownBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_threshold: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 20.0
    take_profit_pct: PositiveFloat = 40.0
    max_drawdown_pct: PositiveFloat = 30.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class EmaRsiDrawdownBracketLong(Strategy):
    """Long above EMA200 with RSI confirmation, percent brackets, equity drawdown halt.

    FMZ index 5270 (Adaptive-Trend-Following-Strategy-with-Dynamic-Drawdown-Control-System.md).
    Pine enters long when ``close > ema`` and ``rsi > 50`` while flat; closes on
    ``close < ema`` or ``rsi < 50``; 20% stop / 40% take-profit from the average
    entry; ``close_all`` when equity drawdown exceeds 30%. Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces Pine 10% equity sizing). The
    percent brackets are derived every completed bar from the actual ``avg_px_open`` (so a
    restarted position is protected immediately); a bracket breach, the drawdown halt, or a
    net position without a strategy position record closes reduce-only and latches (cancel
    open orders, keep closing) until actually flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill brackets, exit latch.
    """

    def __init__(self, config: EmaRsiDrawdownBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._in_trade = False
        self._peak_equity: float | None = None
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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._update_drawdown()
        is_long = self.portfolio.is_net_long(trade_id)
        long_cond, exit_cond = self._advance(bar, trade=True)

        bracket_hit = is_long and self._bracket_hit(high, low)
        if self._exit_pending or bracket_hit:
            if self._latch_exit(is_long):
                return
            self._reset_trade()
            is_long = False

        if long_cond is None:
            return

        if self._drawdown_exceeded():
            if is_long or self._has_pending():
                self._latch_exit(is_long)
                self._reset_trade()
            return

        if self._in_trade and exit_cond and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_trade()
            is_long = False

        if self._has_pending():
            return

        if long_cond and not self._in_trade and not is_long:
            self._enter(OrderSide.BUY, close)

        self._in_trade = self.portfolio.is_net_long(trade_id)

    def _bracket_hit(self, high: float, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        return low * 100.0 <= entry * (100.0 - sl) or high * 100.0 >= entry * (100.0 + tp)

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

    def _reset_trade(self) -> None:
        self._in_trade = False

    def _update_drawdown(self) -> None:
        assert self.instrument is not None
        equity_map = self.portfolio.equity(venue=self.config.instrument_id.venue)
        equity = equity_map.get(self.instrument.settlement_currency)
        if equity is None:
            return
        value = equity.as_double()
        if self._peak_equity is None:
            self._peak_equity = value
        else:
            self._peak_equity = max(self._peak_equity, value)

    def _drawdown_exceeded(self) -> bool:
        if self._peak_equity is None or self._peak_equity <= 0.0:
            return False
        assert self.instrument is not None
        equity_map = self.portfolio.equity(venue=self.config.instrument_id.venue)
        equity = equity_map.get(self.instrument.settlement_currency)
        if equity is None:
            return False
        dd = (self._peak_equity - equity.as_double()) / self._peak_equity * 100.0
        return dd > float(self.config.max_drawdown_pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool | None, bool]:
        close = bar.close.as_double()
        self._ema.update_raw(close)
        self._rsi.update(close)
        if not self._ema.initialized or not self._rsi.initialized:
            return None, False
        ema_val = float(self._ema.value)
        rsi_val = float(self._rsi.value)
        if not trade:
            return None, False
        long_cond = close > ema_val and rsi_val > float(self.config.rsi_threshold)
        exit_cond = close < ema_val or rsi_val < float(self.config.rsi_threshold)
        return long_cond, exit_cond

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
            ),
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
    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._rsi.reset()
        self._peak_equity = None
        self._exit_pending = False
        self._reset_trade()
