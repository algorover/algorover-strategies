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


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._pending_gains: list[float] = []
        self._pending_losses: list[float] = []

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._pending_gains.append(gain)
            self._pending_losses.append(loss)
            if len(self._pending_gains) < self._length:
                return None
            self._avg_gain = sum(self._pending_gains) / self._length
            self._avg_loss = sum(self._pending_losses) / self._length
        else:
            assert self._avg_loss is not None
            self._avg_gain = ((self._length - 1) * self._avg_gain + gain) / self._length
            self._avg_loss = ((self._length - 1) * self._avg_loss + loss) / self._length
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._avg_gain = None
        self._avg_loss = None
        self._pending_gains.clear()
        self._pending_losses.clear()


STRATEGY_SLUG = "ema-rsi-extreme-ma-cross-exit-flip"


class EmaRsiExtremeMaCrossExitFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 9
    trend_ma_length: PositiveInt = 200
    short_ma_length: PositiveInt = 30
    long_ma_length: PositiveInt = 50
    oversold_level: PositiveFloat = 20.0
    overbought_level: PositiveFloat = 80.0
    signal_gap_bars: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaRsiExtremeMaCrossExitFlip(Strategy):
    """RSI extreme reversals gated by EMA stack; MA-cross exits.

    FMZ index 5447 (Trend-Tracking-Moving-Average-RSI-Strategy.md). Pine long on
    RSI rising from below 20 after 10+ bars since the last setup; short on RSI
    falling from above 80; exit long when EMA50 crosses under EMA30 and exit
    short on EMA30 crossing under EMA50. Pine ``maxLoss=3000`` on 100% equity
    mapped to ``stop_loss_pct=3``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. When a close (signal exit or opposite entry) is submitted on
    the bar, the new entry is deferred until ``on_position_closed`` proves the account flat
    with no pending orders. The percent stop fixed at the signal close is the loss exit;
    after a restart it is rebuilt from the actual ``avg_px_open``, and a net position
    without a strategy position record is closed. Stop breaches close reduce-only and latch
    (cancel open orders, keep closing) until actually flat with nothing pending.

    Review 2026-08-21: MA cross exits use Pine ``crossunder(x[1], y[1])`` timing.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip, exit latch.
    """

    def __init__(self, config: EmaRsiExtremeMaCrossExitFlipConfig) -> None:
        super().__init__(config)
        if config.short_ma_length >= config.long_ma_length:
            raise ValueError("short_ma_length must be less than long_ma_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._trend = ExponentialMovingAverage(int(config.trend_ma_length))
        self._short = ExponentialMovingAverage(int(config.short_ma_length))
        self._long = ExponentialMovingAverage(int(config.long_ma_length))
        self._prev_rsi: float | None = None
        self._prev_short: float | None = None
        self._prev_long: float | None = None
        self._prev_prev_short: float | None = None
        self._prev_prev_long: float | None = None
        self._bars_since_buy_setup = 0
        self._bars_since_sell_setup = 0
        self._prev_bars_since_buy_setup = 0
        self._prev_bars_since_sell_setup = 0
        self._stop_price = 0.0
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
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            is_long, bar.high.as_double(), bar.low.as_double(),
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            self._stop_price = 0.0
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        closing = False
        if is_long and signals["exit_long"]:
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_price = 0.0
            is_long, closing = False, True
        if is_short and signals["exit_short"]:
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_price = 0.0
            is_short, closing = False, True

        side: OrderSide | None = None
        if signals["buy"]:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                is_short, closing = False, True
            if not is_long:
                side = OrderSide.BUY
        elif signals["sell"]:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                self._stop_price = 0.0
                is_long, closing = False, True
            if not is_short:
                side = OrderSide.SELL
        if side is None:
            return
        if closing:
            # Close first; open only once actually flat with nothing pending.
            self._deferred_entry = (side, close)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, close: float) -> None:
        pct = float(self.config.stop_loss_pct) / 100.0
        self._stop_price = close * (1.0 - pct) if side == OrderSide.BUY else close * (1.0 + pct)
        self._enter(side, close)

    def _stop_hit(self, is_long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            # No recorded stop (restart/external): rebuild it from the actual average fill.
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0:
                return True
            pct = float(self.config.stop_loss_pct) / 100.0
            self._stop_price = entry * (1.0 - pct) if is_long else entry * (1.0 + pct)
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        ohlc4 = (bar.open.as_double() + high + low + close) / 4.0
        rsi_val = self._rsi.update(ohlc4)
        self._trend.update_raw(close)
        self._short.update_raw(close)
        self._long.update_raw(close)

        prev_rsi = self._prev_rsi
        prev_short = self._prev_short
        prev_long = self._prev_long
        self._prev_bars_since_buy_setup = self._bars_since_buy_setup
        self._prev_bars_since_sell_setup = self._bars_since_sell_setup

        buy_setup = (
            prev_rsi is not None
            and rsi_val is not None
            and prev_rsi < rsi_val
            and prev_rsi < float(self.config.oversold_level)
        )
        sell_setup = (
            prev_rsi is not None
            and rsi_val is not None
            and prev_rsi > rsi_val
            and prev_rsi > float(self.config.overbought_level)
        )
        if buy_setup:
            self._bars_since_buy_setup = 0
        else:
            self._bars_since_buy_setup += 1
        if sell_setup:
            self._bars_since_sell_setup = 0
        else:
            self._bars_since_sell_setup += 1

        if rsi_val is not None:
            self._prev_rsi = rsi_val

        if not (
            self._short.initialized
            and self._long.initialized
            and prev_short is not None
            and prev_long is not None
            and rsi_val is not None
            and prev_rsi is not None
        ):
            if self._short.initialized and self._long.initialized:
                short_val = float(self._short.value)
                long_val = float(self._long.value)
                if prev_short is not None and prev_long is not None:
                    self._prev_prev_short = prev_short
                    self._prev_prev_long = prev_long
                self._prev_short = short_val
                self._prev_long = long_val
            return None

        short_val = float(self._short.value)
        long_val = float(self._long.value)
        buy = buy_setup and self._prev_bars_since_buy_setup > int(self.config.signal_gap_bars)
        sell = sell_setup and self._prev_bars_since_sell_setup > int(self.config.signal_gap_bars)
        prev_prev_short = self._prev_prev_short
        prev_prev_long = self._prev_prev_long
        exit_long = (
            prev_prev_long is not None
            and prev_prev_short is not None
            and prev_prev_long >= prev_prev_short
            and prev_long < prev_short
        )
        exit_short = (
            prev_prev_short is not None
            and prev_prev_long is not None
            and prev_prev_short >= prev_prev_long
            and prev_short < prev_long
        )

        self._prev_prev_short = prev_short
        self._prev_prev_long = prev_long
        self._prev_short = short_val
        self._prev_long = long_val

        if not trade:
            return None
        return {
            "buy": buy,
            "sell": sell,
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._trend.reset()
        self._short.reset()
        self._long.reset()
        self._prev_rsi = None
        self._prev_short = self._prev_long = None
        self._prev_prev_short = self._prev_prev_long = None
        self._bars_since_buy_setup = 0
        self._bars_since_sell_setup = 0
        self._prev_bars_since_buy_setup = 0
        self._prev_bars_since_sell_setup = 0
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
