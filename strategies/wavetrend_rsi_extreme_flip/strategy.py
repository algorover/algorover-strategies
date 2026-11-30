from __future__ import annotations

from datetime import timedelta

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


STRATEGY_SLUG = "wavetrend-rsi-extreme-flip"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class WavetrendRsiExtremeFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    allow_long: bool = True
    allow_short: bool = True
    wt_channel_length: PositiveInt = 10
    wt_average_length: PositiveInt = 21
    rsi_period: PositiveInt = 14
    rsi_oversold: PositiveFloat = 25.0
    rsi_overbought: PositiveFloat = 75.0
    wt_oversold: float = -60.0
    wt_overbought: float = 60.0
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class WavetrendRsiExtremeFlip(Strategy):
    """WaveTrend plus RSI extreme reversal entries with zone exits.

    FMZ index 3488 (Volatility-Trend-Tracking-Strategy.md). Executable Pine: long when
    ``rsi < 25 and wt < -60`` with bearish bar; short when ``rsi > 75 and wt > 60`` with
    bullish bar; ``strategy.close_all`` when the active extreme clears. The Pine
    underwater add-on condition is evaluated but never submits here: entries only
    open when flat (single NETTING position, no adds). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL`` (``basePeriod: 15m`` ignored — no 15m on Binance perps).
    Martingale/date filters omitted. Review 2026-08-14: flip closes before pending
    gate; only new entries check pending.

    V3: openings are sized from ``initial_capital x leverage x order_fraction`` under
    the Runtime current-equity exposure cap. An opposite-side signal while a position
    is open (not produced by the source signals, which need flat or same side) only
    closes reduce-only and never opens on the same bar. An added ``stop_loss_pct``
    from the actual average fill closes reduce-only through a persistent exit latch.
    """

    def __init__(self, config: WavetrendRsiExtremeFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._esa: float | None = None
        self._d: float | None = None
        self._wt: float | None = None
        self._rsi_up: float | None = None
        self._rsi_down: float | None = None
        self._prev_close: float | None = None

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
        if signals is None:
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if signals["long"] and self.config.allow_long:
            if is_short:
                # Close the opposite side first; never open while it is still open.
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if not is_long and not self._has_pending():
                self._enter(OrderSide.BUY, close)
                is_long = True
        if signals["short"] and self.config.allow_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if not is_short and not self._has_pending():
                self._enter(OrderSide.SELL, close)

        if signals["exit"] and (is_long or is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _avg_open_px(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0

        change = 0.0 if self._prev_close is None else close - self._prev_close
        self._prev_close = close
        self._rsi_up = rma_next(self._rsi_up, max(change, 0.0), int(self.config.rsi_period))
        self._rsi_down = rma_next(self._rsi_down, max(-change, 0.0), int(self.config.rsi_period))
        if self._rsi_up is None or self._rsi_down is None:
            return None
        if self._rsi_down == 0.0:
            rsi = 100.0
        elif self._rsi_up == 0.0:
            rsi = 0.0
        else:
            rsi = 100.0 - (100.0 / (1.0 + self._rsi_up / self._rsi_down))

        n1 = int(self.config.wt_channel_length)
        n2 = int(self.config.wt_average_length)
        self._esa = ema_next(self._esa, hlc3, n1)
        self._d = ema_next(self._d, abs(hlc3 - self._esa) if self._esa is not None else 0.0, n1)
        if self._esa is None or self._d is None:
            return None
        ci = (hlc3 - self._esa) / (0.015 * self._d) if self._d > 0.0 else 0.0
        self._wt = ema_next(self._wt, ci, n2)
        if self._wt is None:
            return None

        bar_dir = 1 if close > open_ else -1 if close < open_ else 0
        overs = rsi < float(self.config.rsi_oversold) and self._wt < float(self.config.wt_oversold)
        overb = rsi > float(self.config.rsi_overbought) and self._wt > float(self.config.wt_overbought)

        if not trade:
            return None

        avg_px = self._avg_open_px()
        is_flat = not self.portfolio.is_net_long(self.config.instrument_id) and not self.portfolio.is_net_short(
            self.config.instrument_id,
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        long_entry = (is_flat or (is_long and avg_px is not None and close < avg_px)) and overs and bar_dir == -1
        short_entry = (is_flat or (is_short and avg_px is not None and close > avg_px)) and overb and bar_dir == 1
        exit_signal = (is_long and not overs) or (is_short and not overb)
        return {"long": long_entry, "short": short_entry, "exit": exit_signal}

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
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._avg_open_px()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._esa = None
        self._d = None
        self._wt = None
        self._rsi_up = None
        self._rsi_down = None
        self._prev_close = None
