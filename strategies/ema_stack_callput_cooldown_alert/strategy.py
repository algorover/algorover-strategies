from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "ema-stack-callput-cooldown-alert"


class EmaStackCallputCooldownAlertConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_5_length: PositiveInt = 15
    ema_10_length: PositiveInt = 30
    ema_15_length: PositiveInt = 45
    ema_20_length: PositiveInt = 60
    ema_50_length: PositiveInt = 150
    cooldown_bars: PositiveInt = 6
    warning_multiplier: PositiveFloat = 2.5
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaStackCallputCooldownAlert(Strategy):
    """Multi-EMA call/put entries with cooldown and EMA-spread warning exits.

    FMZ index 3890 (Multi-EMA-Crossover-Momentum-Alert-Trading-Strategy.md).
    Executable Pine: uptrend ``ema10>ema20`` and ``close>ema50`` opens call when
    ``ema5`` rises above prior and ``ema10``; downtrend mirror for puts. Close call
    when ``close<=ema15``; close put when ``close>=ema15``. Optional warning closes
    on EMA5/10 spread shock.     ``ema200`` is plot-only. Source ``period: 3h`` →
    ``1-HOUR-LAST-EXTERNAL`` (Binance no 3h); EMA/cooldown lengths scaled 3×.

    "Call" and "put" are long and short positions on the single perpetual instrument; no
    options are traded. Opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot and only when flat with nothing pending. An
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price. Every exit
    latches (cancel open orders, keep closing) until actually flat with nothing pending; the
    cooldown starts when the exit begins. A position found without call/put state after a
    restart adopts its actual side so the source exits and the stop keep applying.

    Changelog:
    - 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit, exit latch
      and restart state adoption.
    - 2026-08-18: Fix warning diff deque indexing (diffNow vs diff1, avgChange window).
  """

    def __init__(self, config: EmaStackCallputCooldownAlertConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.ema_5_length >= config.ema_10_length:
            raise ValueError("ema_5_length must be less than ema_10_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema5 = ExponentialMovingAverage(int(config.ema_5_length))
        self._ema10 = ExponentialMovingAverage(int(config.ema_10_length))
        self._ema15 = ExponentialMovingAverage(int(config.ema_15_length))
        self._ema20 = ExponentialMovingAverage(int(config.ema_20_length))
        self._ema50 = ExponentialMovingAverage(int(config.ema_50_length))
        self._prev_ema5: float | None = None
        self._diff_history: deque[float] = deque(maxlen=6)
        self._position_state = 0
        self._bars_since_close: int | None = None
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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and self._position_state == 0 and not self._exit_pending:
            # Restart or lost state: adopt the actual side so source exits keep applying.
            self._position_state = 1 if is_long else -1
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        self._trade(bar, signals, is_long=is_long, is_short=is_short)
        if self._bars_since_close is not None:
            self._bars_since_close += 1

    def _trade(self, bar: Bar, signals, *, is_long: bool, is_short: bool) -> None:
        open_call, close_call, open_put, close_put = signals
        close = bar.close.as_double()
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        source_exit = (close_call and self._position_state == 1) or (
            close_put and self._position_state == -1
        )
        if self._exit_pending or stop_hit or source_exit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position or self._has_pending():
            return

        if open_call and self._position_state == 0:
            if self._enter(OrderSide.BUY, close):
                self._position_state = 1
                self._bars_since_close = None
        elif open_put and self._position_state == 0:
            if self._enter(OrderSide.SELL, close):
                self._position_state = -1
                self._bars_since_close = None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        if not self._exit_pending:
            self._bars_since_close = 0
        self._exit_pending = True
        self._position_state = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._ema5.update_raw(close)
        self._ema10.update_raw(close)
        self._ema15.update_raw(close)
        self._ema20.update_raw(close)
        self._ema50.update_raw(close)

        ready = (
            self._ema5.initialized
            and self._ema10.initialized
            and self._ema15.initialized
            and self._ema20.initialized
            and self._ema50.initialized
        )
        if not ready:
            return None

        ema5 = float(self._ema5.value)
        ema10 = float(self._ema10.value)
        ema15 = float(self._ema15.value)
        ema20 = float(self._ema20.value)
        ema50 = float(self._ema50.value)

        diff_now = abs((ema5 - ema10) / ema10 * 100.0)
        self._diff_history.append(diff_now)

        if not trade:
            self._prev_ema5 = ema5
            return None

        prev_ema5 = self._prev_ema5
        uptrend = ema10 > ema20 and close > ema50
        downtrend = ema10 < ema20 and close < ema50
        ema_check_call = prev_ema5 is not None and ema5 > prev_ema5 and ema5 > ema10
        ema_check_put = prev_ema5 is not None and ema5 < prev_ema5 and ema5 < ema10
        cooldown_ok = (
            self._bars_since_close is None
            or self._bars_since_close >= int(self.config.cooldown_bars)
        )

        open_call = (
            uptrend
            and ema_check_call
            and self._position_state == 0
            and cooldown_ok
        )
        open_put = (
            downtrend
            and ema_check_put
            and self._position_state == 0
            and cooldown_ok
        )
        close_call = self._position_state == 1 and close <= ema15
        close_put = self._position_state == -1 and close >= ema15

        if self._position_state != 0 and len(self._diff_history) >= 6:
            diffs = list(self._diff_history)
            diff_now, diff1, diff2, diff3, diff4, diff5 = (
                diffs[5],
                diffs[4],
                diffs[3],
                diffs[2],
                diffs[1],
                diffs[0],
            )
            avg_change = (
                abs(diff1 - diff2)
                + abs(diff2 - diff3)
                + abs(diff3 - diff4)
                + abs(diff4 - diff5)
            ) / 4.0
            latest_change = abs(diff_now - diff1)
            is_warning = (
                latest_change > float(self.config.warning_multiplier) * avg_change
                and diff_now < diff1
            )
            if is_warning:
                if self._position_state == 1:
                    close_call = True
                elif self._position_state == -1:
                    close_put = True

        self._prev_ema5 = ema5
        return open_call, close_call, open_put, close_put

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._ema5.reset()
        self._ema10.reset()
        self._ema15.reset()
        self._ema20.reset()
        self._ema50.reset()
        self._prev_ema5 = None
        self._diff_history.clear()
        self._position_state = 0
        self._bars_since_close = None
        self._exit_pending = False
