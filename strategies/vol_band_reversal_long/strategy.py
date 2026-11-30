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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vol-band-reversal-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class _PineEma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._alpha = 2.0 / (length + 1.0)

    def update(self, src: float) -> float:
        if self.value is None:
            self.value = src
        else:
            self.value = self._alpha * src + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class VolBandReversalLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    band_average: PositiveInt = 2
    volatility_period: PositiveInt = 3
    deviation_factor: PositiveFloat = 3.33
    lower_band_adjustment: PositiveFloat = 0.9
    stop_loss_pct: PositiveFloat = 6.0
    exit_on: str = "touch_upperband"
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class VolBandReversalLong(Strategy):
    """Volatility-band three-bar bounce long with stop and upper-band exit.

    FMZ index 3479 (Long-Term-Quantitative-Strategy-Based-on-Volatility-Bands-Reversal.md).
    Long on ``close[2] < down[2] and close[1] > down[1] and close > close[1]``.
    Exit on 6% stop, optional Sell pattern, or upper-band crossover (default).
    Source ``period: 14m`` → ``1-HOUR-LAST-EXTERNAL`` (Binance has no 14m); lengths
    rescaled 14m→1h (av 8→2, vp 13→3). ``notional_fraction`` replaces risk-based qty.
    Review 2026-08-14: ``down`` uses the same ``ema(medianAvg, av)`` as ``up``, not
    ``emaMediaAvg``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The source
    close-based percent stop is measured from the actual average fill (``avg_px_open``)
    so it survives restarts; a hit (or a long without a strategy position record) cancels
    orders and latches reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: VolBandReversalLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        if config.exit_on not in ("touch_upperband", "sell_signal"):
            raise ValueError("exit_on must be touch_upperband or sell_signal")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        av = int(config.band_average)
        self._ema_dev_high = _PineEma(av)
        self._ema_median = _PineEma(av)
        self._ema_band_base = _PineEma(av)
        self._typical_hist: deque[float] = deque(maxlen=int(config.volatility_period))
        self._close_hist: deque[float] = deque(maxlen=3)
        self._down_hist: deque[float] = deque(maxlen=3)
        self._up_hist: deque[float] = deque(maxlen=3)
        self._prev_close: float | None = None
        self._prev_up: float | None = None
        self._prev_src: float | None = None
        self._prev_low: float | None = None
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
        state = self._advance(bar, trade=True)
        close = bar.close.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(close)
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if state is None:
            return
        if is_long:
            exit_sell = (
                self.config.exit_on == "sell_signal"
                and state["sell"]
            )
            exit_upper = (
                self.config.exit_on == "touch_upperband"
                and (
                    _crossed_over(state["prev_close"], state["prev_up"], close, state["up"])
                    or _crossed_over(state["prev_close"], state["prev_up"], high, state["up"])
                )
            )
            if exit_sell or exit_upper:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if self._has_pending():
            return
        if not is_long and state["buy"]:
            self._enter(close)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        src = (high + low + close) / 3.0
        prev_src = self._prev_src
        prev_low = self._prev_low
        if prev_src is not None and prev_low is not None:
            typical = (src - prev_low) if src >= prev_src else (prev_src - low)
            self._typical_hist.append(typical)
        self._prev_src = src
        self._prev_low = low

        up = down = 0.0
        ready = False
        if len(self._typical_hist) >= int(self.config.volatility_period):
            deviation = sum(self._typical_hist) / float(self.config.volatility_period)
            deviation *= float(self.config.deviation_factor)
            dev_high = self._ema_dev_high.update(deviation)
            dev_low = float(self.config.lower_band_adjustment) * dev_high
            median_avg = self._ema_median.update(src)
            ema_band = self._ema_band_base.update(median_avg)
            up = ema_band + dev_high
            down = ema_band - dev_low
            ready = True

        buy = sell = False
        prev_close_for_cross = self._prev_close
        prev_up_for_cross = self._prev_up
        if ready:
            self._close_hist.append(close)
            self._down_hist.append(down)
            self._up_hist.append(up)
            if len(self._close_hist) >= 3:
                c0, c1, c2 = list(self._close_hist)
                d0, d1, d2 = list(self._down_hist)
                u0, u1, u2 = list(self._up_hist)
                buy = c2 < d2 and c1 > d1 and c0 > c1
                sell = c2 > u2 and c1 < u1 and c0 < c1

        result = None
        if trade and ready:
            result = {
                "buy": buy,
                "sell": sell,
                "up": up,
                "prev_close": prev_close_for_cross if prev_close_for_cross is not None else close,
                "prev_up": prev_up_for_cross if prev_up_for_cross is not None else up,
            }
        if ready:
            self._prev_close = close
            self._prev_up = up
        return result

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def _stop_hit(self, close: float) -> bool:
        """Source close-based percent stop from the actual average fill; restart-safe."""
        entry = self._avg_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        return close * 100.0 < entry * (100.0 - float(self.config.stop_loss_pct))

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
        self._ema_dev_high.reset()
        self._ema_median.reset()
        self._ema_band_base.reset()
        self._typical_hist.clear()
        self._close_hist.clear()
        self._down_hist.clear()
        self._up_hist.clear()
        self._prev_close = None
        self._prev_up = None
        self._prev_src = None
        self._prev_low = None
        self._exit_pending = False
