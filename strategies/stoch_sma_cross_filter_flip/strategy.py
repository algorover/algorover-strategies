from __future__ import annotations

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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Price
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-sma-cross-filter-flip"


class StochSmaCrossFilterFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period_k: PositiveInt = 15
    smooth_k: PositiveInt = 3
    period_d: PositiveInt = 3
    sto_buy: PositiveFloat = 20.0
    sto_sell: PositiveFloat = 80.0
    sma_high_period: PositiveInt = 50
    sma_low_period: PositiveInt = 50
    sma_filter_enabled: bool = True
    tp_pnl_usd: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochSmaCrossFilterFlip(Strategy):
    """Stochastic crossover with SMA high/low filter (long/short flip).

    FMZ index 3688 (Quant-Strategy-with-Stochastic-Signal-SMA-Filter-and-Random-
    Stop-loss-take-profit.md). Pine Low Risk: long on ``crossover(k,d)`` with
    ``d <= 20``, ``close < sma(low)`` and ``open < sma(low)``; short symmetric
    with ``d >= 80``. Default dollar PNL take-profit (``tp_pnl=1``) closes all
    when open profit reaches threshold.     Hedge martingale and percent brackets
    (defaults disabled) omitted on NETTING OMS. Source ``period: 15m`` →
    ``15-MINUTE-LAST-EXTERNAL``.

    Changelog 2026-08-17: skip crossover until prior k/d exist; after dollar
    TP close continue to flip signals (NETTING adaptation).

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders use the shared managed
    capital fraction (``initial_capital x leverage x order_fraction``, replacing the
    account-balance ``notional_fraction``) with the Runtime exposure snapshot. A flip or
    a signal on the dollar take-profit bar closes reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending. Added ``stop_loss_pct`` loss
    exit from the actual average fill on completed bars; it (or a position without an
    average entry, e.g. after a restart) cancels open orders and latches reduce-only
    closes until flat.
    """

    def __init__(self, config: StochSmaCrossFilterFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        maxlen = max(int(config.period_k), int(config.sma_high_period), int(config.sma_low_period)) + 10
        self._highs: deque[float] = deque(maxlen=maxlen)
        self._lows: deque[float] = deque(maxlen=maxlen)
        self._closes: deque[float] = deque(maxlen=maxlen)
        self._raw_k: deque[float] = deque(maxlen=config.smooth_k)
        self._k_values: deque[float] = deque(maxlen=config.period_d + 2)
        self._prev_k: float | None = None
        self._prev_d: float | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        events = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if events is None or self._has_pending():
            return
        long_sig, short_sig = events
        close = bar.close.as_double()
        side = OrderSide.BUY if long_sig else OrderSide.SELL if short_sig else None

        if in_position:
            pnl = self._open_pnl(close)
            if pnl is not None and pnl >= float(self.config.tp_pnl_usd):
                # Dollar take-profit; a signal on the same bar opens only once flat.
                self._deferred_entry = (side, close) if side is not None else None
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        if side is None:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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
        """Percent stop from the actual average fill, scaled by 100 to avoid float misses."""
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_px = bar.open.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        raw_k = self._raw_stoch_k()
        if raw_k is not None:
            self._raw_k.append(raw_k)
        k = self._smooth_k()
        if k is not None:
            self._k_values.append(k)
        d = self._smooth_d()
        if k is None or d is None:
            return None

        long_sig = short_sig = False
        if trade and self._prev_k is not None and self._prev_d is not None:
            cross_up = self._prev_k <= self._prev_d and k > d
            cross_dn = self._prev_k >= self._prev_d and k < d
            if self.config.sma_filter_enabled:
                high_line = self._sma(self._highs, int(self.config.sma_high_period))
                low_line = self._sma(self._lows, int(self.config.sma_low_period))
                if high_line is None or low_line is None:
                    self._prev_k, self._prev_d = k, d
                    return None
                long_sig = (
                    cross_up
                    and d <= float(self.config.sto_buy)
                    and close < low_line
                    and open_px < low_line
                )
                short_sig = (
                    cross_dn
                    and d >= float(self.config.sto_sell)
                    and close > high_line
                    and open_px > high_line
                )
            else:
                long_sig = cross_up and d <= float(self.config.sto_buy)
                short_sig = cross_dn and d >= float(self.config.sto_sell)

        self._prev_k, self._prev_d = k, d
        if not trade:
            return None
        return long_sig, short_sig

    def _sma(self, values: deque[float], period: int) -> float | None:
        if len(values) < period:
            return None
        window = list(values)[-period:]
        return sum(window) / period

    def _raw_stoch_k(self) -> float | None:
        period = int(self.config.period_k)
        if len(self._highs) < period:
            return None
        highs = list(self._highs)[-period:]
        lows = list(self._lows)[-period:]
        highest, lowest = max(highs), min(lows)
        close = self._closes[-1]
        if highest == lowest:
            return 50.0
        return 100.0 * (close - lowest) / (highest - lowest)

    def _smooth_k(self) -> float | None:
        if len(self._raw_k) < self.config.smooth_k:
            return None
        values = list(self._raw_k)[-self.config.smooth_k :]
        return sum(values) / len(values)

    def _smooth_d(self) -> float | None:
        if len(self._k_values) < self.config.period_d:
            return None
        values = list(self._k_values)[-self.config.period_d :]
        return sum(values) / len(values)

    def _open_pnl(self, mark: float) -> float | None:
        assert self.instrument is not None
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        last_px = Price.from_str(f"{mark:.8f}")
        return sum(position.unrealized_pnl(last_px).as_double() for position in positions)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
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
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_k.clear()
        self._k_values.clear()
        self._prev_k: float | None = None
        self._prev_d: float | None = None
