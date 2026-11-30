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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vo-obv-cross-long"


class VoObvCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vo_length: PositiveInt = 20
    obv_sma_length: PositiveInt = 20
    volume_threshold: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class VoObvCrossLong(Strategy):
    """Long-only volume oscillator cross with OBV SMA confirmation.

    FMZ index 3167 (基于双指标交叉确认的动量波动量化交易策略-Dual-Indicator-Cross-Confirmation-Momentum-Volume-Quantitative-Trading-Strategy.md).
    Pine: VO = EMA(volume,20)-SMA(volume,20); long on VO crossing above threshold
    with OBV above its SMA; closes on VO crossing below negative threshold with
    OBV below SMA. ATR plot in source is not used in order logic. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    2026-08-13: Snapshot ``_prev_vo`` before ``_advance`` so VO crossover uses
    prior-bar VO, not the value just written inside ``_advance``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar low breaches the percentage from the actual average entry, then latches
    (cancel orders, keep closing) until flat with nothing pending; a long without a
    strategy position record is closed the same way.
    """

    def __init__(self, config: VoObvCrossLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._vol_ema = ExponentialMovingAverage(int(config.vo_length))
        self._vol_sma = SimpleMovingAverage(int(config.vo_length))
        self._obv = 0.0
        self._prev_close: float | None = None
        self._obv_history: deque[float] = deque(maxlen=int(config.obv_sma_length))
        self._prev_vo: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(bar_close=data.close.as_double(), volume=data.volume.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._evaluate(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        buy, sell = signals
        if sell and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif buy and not is_long:
            self._enter(bar.close.as_double())

    def _evaluate(self, bar: Bar) -> tuple[bool, bool] | None:
        """Advance indicators and return the (buy, sell) VO/OBV cross signals when ready."""
        prev_vo = self._prev_vo
        vo, obv_sma = self._advance(
            bar_close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )
        if vo is None or obv_sma is None or prev_vo is None:
            return None
        threshold = float(self.config.volume_threshold)
        neg_threshold = -threshold
        buy = prev_vo <= threshold and vo > threshold and self._obv > obv_sma
        sell = prev_vo >= neg_threshold and vo < neg_threshold and self._obv < obv_sma
        return buy, sell

    def _advance(
        self,
        *,
        bar_close: float,
        volume: float,
    ) -> tuple[float | None, float | None]:
        if self._prev_close is not None:
            if bar_close > self._prev_close:
                self._obv += volume
            elif bar_close < self._prev_close:
                self._obv -= volume
        self._prev_close = bar_close
        self._vol_ema.update_raw(volume)
        self._vol_sma.update_raw(volume)
        if not self._vol_ema.initialized or not self._vol_sma.initialized:
            return None, None
        vo = float(self._vol_ema.value) - float(self._vol_sma.value)
        self._obv_history.append(self._obv)
        if len(self._obv_history) < int(self.config.obv_sma_length):
            self._prev_vo = vo
            return vo, None
        obv_sma = sum(self._obv_history) / len(self._obv_history)
        self._prev_vo = vo
        return vo, obv_sma

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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

    def _stop_hit(self, low: float) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._avg_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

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

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._vol_ema.reset()
        self._vol_sma.reset()
        self._obv = 0.0
        self._prev_close = None
        self._obv_history.clear()
        self._prev_vo = None
        self._exit_pending = False
