from __future__ import annotations

from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi5-ema200-tp-bracket-flip"


class Rsi5Ema200TpBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 5
    rsi_lower: PositiveFloat = 30.0
    rsi_upper: PositiveFloat = 72.0
    rsi_breakout: PositiveFloat = 50.0
    ema_length: PositiveInt = 200
    buy_take_profit_mult: PositiveFloat = 1.05
    sell_take_profit_mult: PositiveFloat = 0.985
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Rsi5Ema200TpBracketFlip(Strategy):
    """RSI(5) cross with EMA(200) filter and percent take-profit exits.

    FMZ index 5073 (移动平均线结合的高效量化交易策略The-Efficient-Quant-Trading-Strategy-Combining.md).
    Buy on RSI crossing above 30 when close < EMA(200) and close < prior daily
    close; sell on RSI crossing below 72 when close > EMA(200) and close >
    prior daily close. Bracket exits use 5% long / 1.5% short multipliers from
    entry and prior daily close. Nautilus RSI is 0-1; thresholds use Pine
    literals divided by 100. Source ``period: 3m`` maps to
    ``3-MINUTE-LAST-EXTERNAL``.

    2026-08-20: fix short exit precedence — Pine parses
    ``close < ma and close <= lastSell*tp or close < lastClose*tp`` as
    ``(close < ma and ...) or (close < lastClose*tp)``, not ``close < ma and (... or ...)``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A signal against an open position closes it reduce-only first
    and opens the new side only in ``on_position_closed`` once flat with nothing pending
    (the port closed and opened in the same bar). The percent take-profit exits are kept but
    are not loss exits. The source has no loss exit, so ``stop_loss_pct`` closes when a
    completed signal bar breaches that distance from the actual average entry (also after a
    restart); a net position without a strategy position record is closed. Risk exits latch
    (cancel orders, reduce-only close) until flat with nothing pending; no entry on that
    path. An entry bar no longer also evaluates the take-profit exit on the same bar.
    """

    def __init__(self, config: Rsi5Ema200TpBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.rsi_lower >= config.rsi_upper:
            raise ValueError("rsi_lower must be less than rsi_upper")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_rsi: float | None = None
        self._last_buy_price: float | None = None
        self._last_sell_price: float | None = None
        self._prior_daily_close: float | None = None
        self._current_day: int | None = None
        self._current_day_last_close: float | None = None
        self._rsi_lower = float(config.rsi_lower) / 100.0
        self._rsi_upper = float(config.rsi_upper) / 100.0
        self._rsi_breakout = float(config.rsi_breakout) / 100.0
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
        if self._has_pending():
            return

        close = bar.close.as_double()
        if signals.buy and not is_long:
            self._last_buy_price = close
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
            return
        if signals.sell and not is_short:
            self._last_sell_price = close
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)
            return

        if signals.exit_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
        elif signals.exit_short and is_short:
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        prev_rsi = self._prev_rsi
        self._update_daily_close(bar, close)
        self._rsi.update_raw(close)
        self._ema.update_raw(close)

        class Signals:
            buy = False
            sell = False
            exit_long = False
            exit_short = False

        signals = Signals()
        if not (self._rsi.initialized and self._ema.initialized):
            return signals

        rsi_val = float(self._rsi.value)
        ema_val = float(self._ema.value)
        prior_daily = self._prior_daily_close

        if trade and prev_rsi is not None and prior_daily is not None:
            rsi_cross_up = prev_rsi <= self._rsi_lower and rsi_val > self._rsi_lower
            rsi_cross_dn = prev_rsi >= self._rsi_upper and rsi_val < self._rsi_upper
            signals.buy = rsi_cross_up and close < ema_val and close < prior_daily
            signals.sell = rsi_cross_dn and close > ema_val and close > prior_daily

            if self._last_buy_price is not None:
                buy_tp = self._last_buy_price * float(self.config.buy_take_profit_mult)
                prior_tp = prior_daily * float(self.config.buy_take_profit_mult)
                breakout_exit = (
                    rsi_val > self._rsi_breakout
                    and close >= prior_daily
                    and (close >= prior_tp or close >= buy_tp)
                )
                signals.exit_long = close >= buy_tp or breakout_exit

            if self._last_sell_price is not None:
                sell_tp = self._last_sell_price * float(self.config.sell_take_profit_mult)
                prior_sell_tp = prior_daily * float(self.config.sell_take_profit_mult)
                signals.exit_short = (
                    (close < ema_val and close <= sell_tp)
                    or close < prior_sell_tp
                )

        self._prev_rsi = rsi_val
        return signals

    def _update_daily_close(self, bar: Bar, close: float) -> None:
        day = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date().toordinal()
        if self._current_day is None:
            self._current_day = day
            self._current_day_last_close = close
            return
        if day != self._current_day:
            self._prior_daily_close = self._current_day_last_close
            self._current_day = day
        self._current_day_last_close = close

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._rsi.reset()
        self._ema.reset()
        self._prev_rsi = None
        self._last_buy_price = None
        self._last_sell_price = None
        self._prior_daily_close = None
        self._current_day = None
        self._current_day_last_close = None
