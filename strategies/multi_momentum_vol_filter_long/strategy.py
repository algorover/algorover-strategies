from __future__ import annotations

import math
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
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "multi-momentum-vol-filter-long"


class MultiMomentumVolFilterLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    volatility_threshold: PositiveFloat = 0.5
    momentum_threshold: float = 0.0
    momentum_3m: PositiveInt = 63
    momentum_6m: PositiveInt = 126
    momentum_9m: PositiveInt = 189
    momentum_12m: PositiveInt = 252
    vol_lookback: PositiveInt = 252
    stop_loss_pct: PositiveFloat = 0.05
    take_profit_pct: PositiveFloat = 0.15
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiMomentumVolFilterLong(Strategy):
    """Composite multi-horizon momentum long with annualized vol filter and brackets.

    FMZ index 3767 (Multi-Period-Momentum-Driven-Adaptive-Volatility-Filtered-Strategy.md).
    Executable Pine: average of four ``close/close[period]-1`` momentums; enter long on
    first bar composite momentum crosses above threshold while annualized stdev of returns
    is below ``VOLATILITY_THRESHOLD``; exit on momentum failure or ``strategy.exit`` pct
    brackets. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Pine momentum bar counts
    are literal chart-bar offsets. Pine percent-of-equity is replaced by managed capital-fraction sizing.

    Managed runtime contract: every long opening is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (long only, no
    adds). The percent brackets are measured from the actual average entry
    (``avg_px_open``), so they survive a restart; a position without a strategy
    record is closed. A bracket hit latches: cancel open orders and keep closing
    reduce-only until actually flat, with no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, average-entry brackets
    and exit latch.
    """

    def __init__(self, config: MultiMomentumVolFilterLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= float(config.stop_loss_pct) < 1.0:
            raise ValueError("stop_loss_pct must be in [0.001, 1)")
        if float(config.take_profit_pct) <= 0.0:
            raise ValueError("take_profit_pct must be positive")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        max_hist = max(
            int(config.momentum_12m),
            int(config.vol_lookback),
        ) + 5
        self._closes: deque[float] = deque(maxlen=max_hist)
        self._returns: deque[float] = deque(maxlen=int(config.vol_lookback))
        self._prev_valid_momentum = False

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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        close, long_entry, exit_signal, valid_momentum = state
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and not self._exit_pending and self._stop_hit(high, low, is_long)
        if self._exit_pending or exit_hit:
            # Bracket exit latches: cancel orders and keep closing until actually flat.
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending():
            return

        if long_entry and not is_long and not is_short:
            self._enter(OrderSide.BUY, close)
        elif is_long and exit_signal:
            self.close_all_positions(trade_id, reduce_only=True)

        self._prev_valid_momentum = valid_momentum

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[float, bool, bool, bool] | None:
        close = bar.close.as_double()
        prev_close = self._closes[-1] if self._closes else None
        self._closes.append(close)
        if prev_close is not None and prev_close > 0.0:
            self._returns.append((close - prev_close) / prev_close)

        composite = self._composite_momentum()
        annualized_vol = self._annualized_volatility()
        valid_vol = annualized_vol is not None and annualized_vol <= float(
            self.config.volatility_threshold
        )
        valid_momentum = composite is not None and composite > float(self.config.momentum_threshold)
        long_entry = False
        exit_signal = False
        if trade and valid_vol:
            long_entry = valid_momentum and not self._prev_valid_momentum
            exit_signal = (not valid_momentum) and self._prev_valid_momentum
        return close, long_entry, exit_signal, valid_momentum

    def _composite_momentum(self) -> float | None:
        closes = list(self._closes)
        if len(closes) < 2:
            return None
        periods = [
            int(self.config.momentum_3m),
            int(self.config.momentum_6m),
            int(self.config.momentum_9m),
            int(self.config.momentum_12m),
        ]
        scores: list[float] = []
        for period in periods:
            if len(closes) <= period:
                continue
            past = closes[-(period + 1)]
            if past <= 0.0:
                continue
            scores.append(closes[-1] / past - 1.0)
        if not scores:
            return None
        return sum(scores) / len(scores)

    def _annualized_volatility(self) -> float | None:
        lookback = int(self.config.vol_lookback)
        if len(self._returns) < lookback:
            return None
        window = list(self._returns)[-lookback:]
        mean = sum(window) / len(window)
        var = sum((x - mean) ** 2 for x in window) / len(window)
        return math.sqrt(var) * math.sqrt(252.0)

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Source percent brackets from the actual average entry, scaled by 100."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        stop_pct = float(self.config.stop_loss_pct) * 100.0
        target_pct = float(self.config.take_profit_pct) * 100.0
        if is_long:
            return low * 100.0 <= avg * (100.0 - stop_pct) or high * 100.0 >= avg * (100.0 + target_pct)
        return high * 100.0 >= avg * (100.0 + stop_pct) or low * 100.0 <= avg * (100.0 - target_pct)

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
        self._deferred_entry = None
        max_hist = max(int(self.config.momentum_12m), int(self.config.vol_lookback)) + 5
        self._closes = deque(maxlen=max_hist)
        self._returns = deque(maxlen=int(self.config.vol_lookback))
        self._prev_valid_momentum = False
