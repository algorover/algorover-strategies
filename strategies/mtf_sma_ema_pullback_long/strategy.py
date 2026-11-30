from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-sma-ema-pullback-long"


class MtfSmaEmaPullbackLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_period_1: PositiveInt = 3
    sma_period_2: PositiveInt = 8
    sma_period_3: PositiveInt = 10
    ema_period: PositiveInt = 5
    max_profit_closes: PositiveInt = 5
    max_bars: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfSmaEmaPullbackLong(Strategy):
    """Triple-SMA pullback long with EMA body filter and bar/profit exits.

    FMZ index 3218 (Multi-Timeframe-Moving-Average-and-EMA-Based-Trend-Strategy.md).
    Executable Pine long when flat, close below SMA(10), close <= SMA(3),
    prior close above SMA(3), open above EMA(5), and SMA(8) falling. Exit when
    ``BarsSinceEntry - 1 >= MaxBars`` or profitable-close count reaches limit.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-13: increment ``BarsSinceEntry`` before ``MaxProfitCount``
    so profitable-close tally matches Pine sequential ``:=`` order.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The source exits are time/profit based, so
    ``stop_loss_pct`` closes the long when a completed bar low breaches that distance from
    the actual average entry (also after a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MtfSmaEmaPullbackLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma1 = SimpleMovingAverage(int(config.sma_period_1))
        self._sma2 = SimpleMovingAverage(int(config.sma_period_2))
        self._sma3 = SimpleMovingAverage(int(config.sma_period_3))
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._prev_close = 0.0
        self._prev_sma1 = 0.0
        self._prev_sma2 = 0.0
        self._have_prev = False
        self._bars_since_entry = 0
        self._max_profit_count = 0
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
            self._advance(data, manage_state=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar, manage_state=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            self._reset_trade_counters()
            if self._latch_exit(is_long):
                return
            is_long = False
        if state is None or self._has_pending():
            return

        close = bar.close.as_double()

        if is_long:
            self._bars_since_entry += 1
            avg_entry = self._entry_price()
            if avg_entry is not None and close > avg_entry and self._bars_since_entry > 1:
                self._max_profit_count += 1
            if (
                self._bars_since_entry - 1 >= int(self.config.max_bars)
                or self._max_profit_count >= int(self.config.max_profit_closes)
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trade_counters()
                return

        if not is_long and state["entry"]:
            self._enter(OrderSide.BUY, close)
            self._bars_since_entry = 1
            self._max_profit_count = 0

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, manage_state: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        self._sma1.update_raw(close)
        self._sma2.update_raw(close)
        self._sma3.update_raw(close)
        self._ema.update_raw(close)
        ready = (
            self._sma1.initialized
            and self._sma2.initialized
            and self._sma3.initialized
            and self._ema.initialized
            and self._have_prev
        )
        if not ready:
            self._prev_close = close
            self._prev_sma1 = float(self._sma1.value) if self._sma1.initialized else close
            self._prev_sma2 = float(self._sma2.value) if self._sma2.initialized else close
            self._have_prev = self._sma1.initialized and self._sma2.initialized
            return None

        sma1 = float(self._sma1.value)
        sma2 = float(self._sma2.value)
        sma3 = float(self._sma3.value)
        ema = float(self._ema.value)
        entry = (
            close < sma3
            and close <= sma1
            and self._prev_close > self._prev_sma1
            and open_ > ema
            and sma2 < self._prev_sma2
        )
        self._prev_close = close
        self._prev_sma1 = sma1
        self._prev_sma2 = sma2
        if not manage_state:
            return None
        return {"entry": entry}

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _reset_trade_counters(self) -> None:
        self._bars_since_entry = 0
        self._max_profit_count = 0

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
        self._sma1.reset()
        self._sma2.reset()
        self._sma3.reset()
        self._ema.reset()
        self._have_prev = False
        self._reset_trade_counters()
        self._exit_pending = False
