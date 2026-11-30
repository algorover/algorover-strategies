from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._avg_gain = gain
            self._avg_loss = loss
            return None
        self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
        self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
        if self._avg_loss == 0:
            self.value = 100.0 if self._avg_gain > 0 else 0.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))
        return self.value

    def reset(self) -> None:
        self._avg_gain = None
        self._avg_loss = None
        self._previous_close = None
        self.value = None


STRATEGY_SLUG = "rsi-div-sr-bracket-flip"


class RsiDivSrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 2
    support_resistance_length: PositiveInt = 8
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.02
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiDivSrBracketFlip(Strategy):
    """RSI-price divergence with Donchian support/resistance and percent brackets.

    FMZ index 3761 (多周期RSI背离与支撑阻力组合量化策略-Multi-Period-RSI-Divergence-with-
    Support-Resistance-Quantitative-Trading-Strategy.md). Bullish divergence long and bearish
    divergence short with 1% stop / 2% take-profit brackets. Source ``period: 10m`` unsupported
    on Binance → ``1-HOUR-LAST-EXTERNAL``; ``rsi_length`` 14→2 and ``support_resistance_length``
  50→8 (10m→1h C1 rescale).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite divergence closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. A bracket touch cancels open orders and closes reduce-only
    through a persistent latch until flat with nothing pending. A position without
    matching brackets (restart) gets both rebuilt from the actual average entry price; a
    net position without a strategy position record is closed through the latch.
    ``stop_loss_pct`` / ``take_profit_pct`` are fractions (0.01 = 1%).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket rebuild after restart and exit latch.
    Changelog 2026-08-17: review C1 length rescale 10m→1h (14→2, 50→8).
    """

    def __init__(self, config: RsiDivSrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.0001 and below 1")
        if not 0.0001 <= config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_length))
        sr_len = int(config.support_resistance_length)
        rsi_len = int(config.rsi_length)
        self._closes: deque[float] = deque(maxlen=max(sr_len, rsi_len))
        self._rsi_vals: deque[float] = deque(maxlen=rsi_len)
        self._prev_price_low: float | None = None
        self._prev_rsi_low: float | None = None
        self._prev_price_high: float | None = None
        self._prev_rsi_high: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._side: OrderSide | None = None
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

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_now = False
        if in_position and not self._exit_pending:
            side = OrderSide.BUY if is_long else OrderSide.SELL
            if self._side != side:
                exit_now = not self._rebuild_bracket(side)
            if self._side == OrderSide.BUY:
                exit_now = exit_now or low <= self._stop_price or high >= self._take_profit_price
            elif self._side == OrderSide.SELL:
                exit_now = exit_now or high >= self._stop_price or low <= self._take_profit_price
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        side_to_open: OrderSide | None = None
        if signals["bull"] and not is_long:
            side_to_open = OrderSide.BUY
        elif signals["bear"] and not is_short:
            side_to_open = OrderSide.SELL
        if side_to_open is None:
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side_to_open, close)
            self._clear_bracket()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side_to_open, close)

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
        self._clear_bracket()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _rebuild_bracket(self, side: OrderSide) -> bool:
        """Rebuild missing brackets from the actual average entry; False when impossible."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return False
        self._set_bracket(side, entry)
        return True

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _set_bracket(self, side: OrderSide, price: float) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        self._side = side
        if side == OrderSide.BUY:
            self._stop_price = price * (1.0 - sl)
            self._take_profit_price = price * (1.0 + tp)
        else:
            self._stop_price = price * (1.0 + sl)
            self._take_profit_price = price * (1.0 - tp)

    def _clear_bracket(self) -> None:
        self._side = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        rsi = self._rsi.update(close)
        self._closes.append(close)
        if rsi is None:
            return None
        self._rsi_vals.append(rsi)
        rsi_len = int(self.config.rsi_length)
        sr_len = int(self.config.support_resistance_length)
        if len(self._closes) < sr_len or len(self._rsi_vals) < rsi_len:
            return None

        support = min(self._closes)
        resistance = max(self._closes)
        price_low = min(list(self._closes)[-rsi_len:])
        price_high = max(list(self._closes)[-rsi_len:])
        rsi_low = min(self._rsi_vals)
        rsi_high = max(self._rsi_vals)

        bull = bear = False
        if (
            trade
            and self._prev_price_low is not None
            and self._prev_rsi_low is not None
            and self._prev_price_high is not None
            and self._prev_rsi_high is not None
        ):
            bull = (
                price_low < self._prev_price_low
                and rsi_low > self._prev_rsi_low
                and close > support
            )
            bear = (
                price_high > self._prev_price_high
                and rsi_high < self._prev_rsi_high
                and close < resistance
            )

        self._prev_price_low = price_low
        self._prev_rsi_low = rsi_low
        self._prev_price_high = price_high
        self._prev_rsi_high = rsi_high
        if not trade:
            return None
        return {"bull": bull, "bear": bear}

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
        self._set_bracket(side, price)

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
        self._rsi.reset()
        self._closes.clear()
        self._rsi_vals.clear()
        self._prev_price_low = None
        self._prev_rsi_low = None
        self._prev_price_high = None
        self._prev_rsi_high = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
