from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import mean, pstdev

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "hybrid-zscore-bb-revert-long"


class HybridZscoreBbRevertLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    lookback_period: PositiveInt = 252
    threshold_high: float = 1.5
    threshold_low: float = -1.5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 280
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HybridZscoreBbRevertLong(Strategy):
    """Return Z-score plus Bollinger band dual-filter long reversion.

    FMZ index 4863 (混合双态Z评分量化策略-Hybrid-Binomial-Z-Score-Quantitative-Strategy.md).
    Executable Pine: ``z_score = (change(close,1) - sma(change, lookback)) /
    stdev(change, lookback)``; enter long when ``z_score < threshold_low`` and
    ``close < lower_band``; close when ``z_score > threshold_high`` and
    ``close > upper_band``. Long-only port of Pine ``strategy.entry/close``.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime: one long position; the opening goes only through the shared
    capital-fraction decision with the Runtime exposure snapshot. The added
    ``stop_loss_pct`` loss exit (not in the source) is measured from the actual
    average fill on completed bars and latches (cancel orders, keep closing
    reduce-only) until flat with nothing pending; no entry on that path. A net
    long without a strategy position record is closed rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch.
    Changelog 2026-08-20: initial port from FMZ hybrid Z-score BB strategy.
    Changelog 2026-08-20: BB and return Z-score use Pine population ``ta.stdev``.
    """

    def __init__(self, config: HybridZscoreBbRevertLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        sma_len = int(config.sma_length)
        lookback = int(config.lookback_period)
        self._closes: deque[float] = deque(maxlen=sma_len + 1)
        self._returns: deque[float] = deque(maxlen=lookback)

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            self._latch_exit(is_long)
            return
        if signals is None or self._has_pending():
            return

        buy_sig, sell_sig = signals
        close = bar.close.as_double()

        if is_long and sell_sig:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if buy_sig and not is_long:
            self._enter(close)

    def _advance(self, close: float) -> tuple[bool, bool] | None:
        prev_close = self._closes[-1] if self._closes else None
        self._closes.append(close)
        if prev_close is not None:
            self._returns.append(close - prev_close)

        sma_len = int(self.config.sma_length)
        lookback = int(self.config.lookback_period)
        closes = list(self._closes)
        returns = list(self._returns)

        if len(closes) < sma_len or len(returns) < lookback:
            return None

        basis = mean(closes[-sma_len:])
        dev = float(self.config.bb_mult) * pstdev(closes[-sma_len:])
        upper_band = basis + dev
        lower_band = basis - dev

        ret_window = returns[-lookback:]
        ret_mean = mean(ret_window)
        ret_stdev = pstdev(ret_window)
        z_score = 0.0 if ret_stdev == 0.0 else (returns[-1] - ret_mean) / ret_stdev

        buy_sig = z_score < float(self.config.threshold_low) and close < lower_band
        sell_sig = z_score > float(self.config.threshold_high) and close > upper_band
        return buy_sig, sell_sig

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position or not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net long without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self._exit_pending = False
        self._closes.clear()
        self._returns.clear()
