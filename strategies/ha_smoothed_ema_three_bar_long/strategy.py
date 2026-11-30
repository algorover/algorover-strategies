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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ha-smoothed-ema-three-bar-long"


class HaSmoothedEmaThreeBarLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_period: PositiveInt = 130
    stop_loss_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 200
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HaSmoothedEmaThreeBarLong(Strategy):
    """Smoothed Heikin-Ashi three-bar momentum long with signal de-duplication.

    FMZ index 4534 (平滑海坚线买卖策略Heikin-Ashi-Smoothed-Buy-and-Sell-Strategy.md).
    EMA-smooths OHLC (Pine ``MaPeriod=65`` on ``2d`` → ``130`` on ``1-DAY`` because
    Binance has no ``2d`` kline). Builds smoothed HA candles; buys when three
    consecutive bullish bodies and rising ``haClose``; closes long on the mirror sell
    pattern. ``last_signal`` blocks same-direction repeats. Source
    ``strategy.entry`` long / ``strategy.close`` only — long-only.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar low breaches the percentage below
    the actual average entry price, then latches (cancel open orders, keep closing)
    until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: HaSmoothedEmaThreeBarLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.ma_period)
        self._ema_open = ExponentialMovingAverage(period)
        self._ema_high = ExponentialMovingAverage(period)
        self._ema_low = ExponentialMovingAverage(period)
        self._ema_close = ExponentialMovingAverage(period)
        self._prev_ma_open: float | None = None
        self._prev_ma_close: float | None = None
        self._ha_open: float | None = None
        self._ha_closes: deque[float] = deque(maxlen=3)
        self._ha_bodies: deque[float] = deque(maxlen=3)
        self._last_signal = 0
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
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        buy, sell = signals
        if buy and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif sell and is_long:
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        self._ema_open.update_raw(o)
        self._ema_high.update_raw(h)
        self._ema_low.update_raw(l)
        self._ema_close.update_raw(c)
        if not all(
            x.initialized
            for x in (self._ema_open, self._ema_high, self._ema_low, self._ema_close)
        ):
            self._prev_ma_open = float(self._ema_open.value)
            self._prev_ma_close = float(self._ema_close.value)
            return None

        ma_open = float(self._ema_open.value)
        ma_high = float(self._ema_high.value)
        ma_low = float(self._ema_low.value)
        ma_close = float(self._ema_close.value)
        if self._prev_ma_open is None or self._prev_ma_close is None:
            self._prev_ma_open = ma_open
            self._prev_ma_close = ma_close
            return None

        ha_close = (ma_open + ma_high + ma_low + ma_close) / 4.0
        if self._ha_open is None:
            ha_open = (self._prev_ma_open + self._prev_ma_close) / 2.0
        else:
            prev_ha_close = self._ha_closes[-1] if self._ha_closes else ha_close
            ha_open = (self._ha_open + prev_ha_close) / 2.0
        body = ha_close - ha_open
        self._ha_open = ha_open
        self._ha_closes.append(ha_close)
        self._ha_bodies.append(body)
        self._prev_ma_open = ma_open
        self._prev_ma_close = ma_close

        if len(self._ha_closes) < 3 or len(self._ha_bodies) < 3:
            return None

        closes = list(self._ha_closes)
        bodies = list(self._ha_bodies)
        buy_cond = (
            bodies[-1] > 0.0
            and bodies[-2] > 0.0
            and bodies[-3] > 0.0
            and closes[-1] > closes[-2] > closes[-3]
        )
        sell_cond = (
            bodies[-1] < 0.0
            and bodies[-2] < 0.0
            and bodies[-3] < 0.0
            and closes[-1] < closes[-2] < closes[-3]
        )
        prev_signal = self._last_signal
        buy = buy_cond and prev_signal in (0, -1)
        sell = sell_cond and prev_signal in (0, 1)
        if buy:
            self._last_signal = 1
        elif sell:
            self._last_signal = -1
        if not trade:
            return None
        return buy, sell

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
