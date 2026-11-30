from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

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

STRATEGY_SLUG = "gaussian-pct-stoch-zone-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class GaussianPctStochZoneFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 100
    channel_mult: PositiveFloat = 2.0
    stoch_period: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    oversold: PositiveFloat = 20.0
    overbought: PositiveFloat = 80.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class GaussianPctStochZoneFlip(Strategy):
    """Percentage Gaussian channel with price stochastic zone long-short flip.

    FMZ index 3712 (Trend-Detection-Strategy-Based-on-Gaussian-Channel-and-Stochastic-RSI-Filter.md).
    Executable Pine uses exponential ``gauss`` midline with percent-width bands and price
    ``ta.stoch(close, high, low, period)`` (not RSI-based StochRSI). Long on lower-band
    cross with dual-line oversold; short on upper-band cross with overbought; exits on
    midline cross or opposite zone. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal (or an exit followed by an entry on the same bar)
    closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders; it never opens
    while the opposite position is live. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual average
    entry price (read from the cache every bar, so it also covers a restart), then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: GaussianPctStochZoneFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        b = math.exp(-1.414 * math.pi / int(config.channel_length))
        self._gauss_a0 = 1.0 - b
        self._gauss_b = b
        self._gauss_f: float | None = None
        self._highs: deque[float] = deque(maxlen=int(config.stoch_period))
        self._lows: deque[float] = deque(maxlen=int(config.stoch_period))
        self._raw_k_hist: deque[float] = deque(maxlen=int(config.smooth_k))
        self._k_smooth_hist: deque[float] = deque(maxlen=int(config.smooth_d))
        self._prev_close: float | None = None
        self._prev_low_band: float | None = None
        self._prev_high_band: float | None = None
        self._prev_mid: float | None = None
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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        pending = self._has_pending()
        signals = None if pending else self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit():
                return
            is_long = is_short = False
        if pending or signals is None:
            return
        close = bar.close.as_double()
        exit_long = signals["long_exit"] and is_long
        exit_short = signals["short_exit"] and is_short
        is_long = is_long and not exit_long
        is_short = is_short and not exit_short
        side: OrderSide | None = None
        if signals["long_entry"] and not is_long:
            side = OrderSide.BUY
        elif signals["short_entry"] and not is_short:
            side = OrderSide.SELL
        if exit_long or exit_short or (side is not None and (is_long or is_short)):
            # Close first; any entry opens only once on_position_closed proves flat.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _gauss(self, src: float) -> float:
        if self._gauss_f is None:
            self._gauss_f = src
        else:
            self._gauss_f = self._gauss_a0 * src + self._gauss_b * self._gauss_f
        return self._gauss_f

    def _stoch_kd(self, close: float, high: float, low: float) -> tuple[float, float] | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < int(self.config.stoch_period):
            return None
        hi = max(self._highs)
        lo = min(self._lows)
        raw = 50.0 if hi <= lo else 100.0 * (close - lo) / (hi - lo)
        self._raw_k_hist.append(raw)
        if len(self._raw_k_hist) < int(self.config.smooth_k):
            return None
        k = sum(self._raw_k_hist) / len(self._raw_k_hist)
        self._k_smooth_hist.append(k)
        if len(self._k_smooth_hist) < int(self.config.smooth_d):
            return None
        d = sum(self._k_smooth_hist) / len(self._k_smooth_hist)
        return k, d

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_low = self._prev_low_band
        prev_high = self._prev_high_band
        prev_mid = self._prev_mid
        mid = self._gauss(close)
        pct = float(self.config.channel_mult) / 100.0
        upper = mid + mid * pct
        lower = mid - mid * pct
        stoch = self._stoch_kd(close, high, low)
        if stoch is None:
            self._prev_close = close
            self._prev_low_band = lower
            self._prev_high_band = upper
            self._prev_mid = mid
            return None
        k, d = stoch
        oversold = k < float(self.config.oversold) and d < float(self.config.oversold)
        overbought = k > float(self.config.overbought) and d > float(self.config.overbought)
        if prev_close is None or prev_low is None or prev_high is None or prev_mid is None:
            self._prev_close = close
            self._prev_low_band = lower
            self._prev_high_band = upper
            self._prev_mid = mid
            return None
        long_entry = _crossed_over(prev_close, prev_low, close, lower) and oversold
        short_entry = _crossed_under(prev_close, prev_high, close, upper) and overbought
        long_exit = _crossed_under(prev_close, prev_mid, close, mid) or overbought
        short_exit = _crossed_over(prev_close, prev_mid, close, mid) or oversold
        self._prev_close = close
        self._prev_low_band = lower
        self._prev_high_band = upper
        self._prev_mid = mid
        if not trade:
            return None
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "long_exit": long_exit,
            "short_exit": short_exit,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Completed-bar loss exit from the actual average entry price (restart safe)."""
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

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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


    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )

    def on_stop(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._gauss_f = None
        self._highs.clear()
        self._lows.clear()
        self._raw_k_hist.clear()
        self._k_smooth_hist.clear()
        self._prev_close = None
        self._prev_low_band = None
        self._prev_high_band = None
        self._prev_mid = None
