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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "hammer-shooting-volume-prob-flip"


class HammerShootingVolumeProbFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 20
    volatility_mult: PositiveFloat = 2.0
    candle_length: PositiveInt = 5
    volume_threshold: PositiveFloat = 100000.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HammerShootingVolumeProbFlip(Strategy):
    """Hammer and shooting-star entries with volume and bull/bear probability filter.

    FMZ index 4149 (Multi-Dimensional-KNN-Algorithm-with-Volume-Price-Candlestick-Pattern-Trading-Strategy.md).
    Pine ``buySignal`` / ``sellSignal`` use hammer/shooting-star patterns, prior-bar color,
    ``probUp`` vs ``probDown``, and ``volume > volumeThreshold``; ``strategy.entry`` long/short.
    KNN arrays in Pine are plot-only and do not gate entries. Source ``period: 2d`` unsupported
    → ``1-DAY-LAST-EXTERNAL``. 2026-08-18: track bear flags separately for ``probDown``
    (doji bars must not inflate bear probability).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders; it never opens while the opposite position is live. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed signal bar breaches the percentage from the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing pending. A
    position without a strategy position record (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HammerShootingVolumeProbFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        clen = int(config.candle_length)
        self._sma_low = SimpleMovingAverage(clen)
        self._sma_high = SimpleMovingAverage(clen)
        self._sma_close = SimpleMovingAverage(clen)
        self._bull_flags: deque[int] = deque(maxlen=clen)
        self._bear_flags: deque[int] = deque(maxlen=clen)
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar=bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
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
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        buy_sig, sell_sig = signals
        close = bar.close.as_double()
        if buy_sig and not is_long:
            side = OrderSide.BUY
        elif sell_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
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

    def _advance(self, *, bar: Bar, trade: bool) -> tuple[bool, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        span = high - low
        is_bullish = close > open_px
        is_bearish = close < open_px

        self._sma_low.update_raw(low)
        self._sma_high.update_raw(high)
        self._sma_close.update_raw(close)
        self._bull_flags.append(1 if is_bullish else 0)
        self._bear_flags.append(1 if is_bearish else 0)

        if (
            not self._sma_low.initialized
            or not self._sma_high.initialized
            or not self._sma_close.initialized
            or len(self._bull_flags) < int(self.config.candle_length)
            or len(self._bear_flags) < int(self.config.candle_length)
        ):
            self._stash(low, high, open_px, close)
            return None

        clen = int(self.config.candle_length)
        bull_sma = sum(self._bull_flags) / clen
        bear_sma = sum(self._bear_flags) / clen
        prob_up = bull_sma / clen
        prob_down = bear_sma / clen

        sma_low = self._sma_low.value
        sma_high = self._sma_high.value
        sma_close = self._sma_close.value
        prev_low = self._prev_low
        prev_high = self._prev_high
        prev_open = self._prev_open
        prev_close = self._prev_close

        is_hammer = False
        is_shooting_star = False
        if span > 0.0 and prev_low is not None and prev_high is not None:
            is_hammer = (
                is_bullish
                and low < sma_low
                and close > sma_close
                and (close - low) / span > 0.6
                and low < prev_low
            )
            is_shooting_star = (
                is_bearish
                and high > sma_high
                and close < sma_close
                and (high - close) / span > 0.6
                and high > prev_high
            )

        buy_sig = False
        sell_sig = False
        if trade and prev_open is not None and prev_close is not None:
            prev_candle_down = prev_close < prev_open
            prev_candle_up = prev_close > prev_open
            vol_ok = volume > float(self.config.volume_threshold)
            buy_sig = (
                is_hammer
                and prev_candle_down
                and prob_up > prob_down
                and vol_ok
            )
            sell_sig = (
                is_shooting_star
                and prev_candle_up
                and prob_down > prob_up
                and vol_ok
            )

        self._stash(low, high, open_px, close)
        return buy_sig, sell_sig

    def _stash(self, low: float, high: float, open_px: float, close: float) -> None:
        self._prev_low = low
        self._prev_high = high
        self._prev_open = open_px
        self._prev_close = close

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._exit_pending = False
        self._deferred_entry = None
        self._sma_low.reset()
        self._sma_high.reset()
        self._sma_close.reset()
        self._bull_flags.clear()
        self._bear_flags.clear()
        self._prev_low = None
        self._prev_high = None
        self._prev_open = None
        self._prev_close = None
