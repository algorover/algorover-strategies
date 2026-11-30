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
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vixfix-linreg-long"


def _linreg(values: deque[float], offset: int = 0) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    sum_x = sum(range(n))
    seq = list(values)
    sum_y = sum(seq)
    sum_xy = sum(i * seq[i] for i in range(n))
    sum_x2 = sum(i * i for i in range(n))
    denom = n * sum_x2 - sum_x * sum_x
    if denom == 0.0:
        return seq[-1]
    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    return intercept + slope * (n - 1 - offset)


class VixfixLinregLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_std: PositiveInt = 22
    bollinger_length: PositiveInt = 20
    bollinger_mult: PositiveFloat = 2.0
    percentile_lookback: PositiveInt = 50
    highest_percentile: PositiveFloat = 0.85
    lowest_percentile: PositiveFloat = 1.01
    linreg_length: PositiveInt = 22
    atr_length: PositiveInt = 22
    atr_multiplier: PositiveFloat = 5.0
    initial_stop_bar: PositiveInt = 5
    consider_vixfix_close: bool = False
    wait_for_close_before_stop: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39
    warmup_days: PositiveInt = 60


class VixfixLinregLong(Strategy):
    """Williams Vix Fix percentile spike with linreg colour entries (long-only).

    Pine computes ``wvf``, Bollinger/percentile spike colouring, and ``linreg(wvf)``.
    Flat-book ``vixFixState`` latches high until entry. Default exits use a ratcheting
    Wilder ATR stop while linreg colour is green; ``consider_vixfix_close`` adds
    orange/red linreg exits. Flat ``f_getStop`` seeds ``lowest(initialStopBar)``;
    ``notional_fraction`` replaces 100% equity sizing. KC inputs are unused in Pine.

    Changelog:
    - 2026-08-12: Fix stop — seed with ``lowest(initial_stop_bar)`` when flat and
      persist the ATR ratchet on ``self._stop_price`` every long bar (Pine ``f_getStop``).
    - 2026-09-26 (Strategy Refactor V3): opening orders go only through the shared managed
      capital-fraction decision with the Runtime exposure snapshot (the source
      ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The source ATR stop
      only fires while linreg is green, so an added ``stop_loss_pct`` loss exit (not in the
      source) closes reduce-only when a completed bar low breaches the percentage from the
      actual average entry, then latches (cancel orders, keep closing) until flat with
      nothing pending; a long without a strategy position record is closed the same way.
    """

    def __init__(self, config: VixfixLinregLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.atr_multiplier < 0.01:
            raise ValueError("atr_multiplier must be >= 0.01")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_length, ma_type=MovingAverageType.WILDER)
        self._close_hist: deque[float] = deque(maxlen=max(config.lookback_std, config.percentile_lookback))
        self._low_hist: deque[float] = deque(maxlen=config.lookback_std)
        self._initial_low_hist: deque[float] = deque(maxlen=int(config.initial_stop_bar))
        self._wvf_hist: deque[float] = deque(maxlen=max(config.bollinger_length, config.percentile_lookback))
        self._linreg_hist: deque[float] = deque(maxlen=config.linreg_length)
        self._prev_linreg: float | None = None
        self._prev_linreg_color = "gray"
        self._vix_state = 0
        self._prev_vix_state = 0
        self._stop_price = 0.0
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_entry, exit_long, stop_price, linreg_color = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            self._stop_price = 0.0
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if is_long and exit_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price = 0.0
            return
        if long_entry and not is_long:
            self._stop_price = stop_price
            self._enter(OrderSide.BUY, close)
        elif is_long:
            # Persist ratchet so the next bar's max(..., stop[1]) cannot loosen.
            self._stop_price = stop_price

    def _linreg_color(self, val: float, prev_val: float | None) -> str:
        if prev_val is None:
            return "gray"
        if val > prev_val:
            return "green" if val > 0.0 else "orange"
        return "lime" if val > 0.0 else "red"

    def _advance(self, bar: Bar) -> tuple[bool, bool, float, str]:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        self.atr.update_raw(high, low, close)
        self._close_hist.append(close)
        self._low_hist.append(low)
        self._initial_low_hist.append(low)

        long_entry = exit_long = False
        # Pine f_getStop while flat: lowest(initialStopBar).
        if self._initial_low_hist:
            stop_price = min(self._initial_low_hist)
        else:
            stop_price = self._stop_price
        linreg_color = self._prev_linreg_color
        is_flat = not self.portfolio.is_net_long(self.config.instrument_id)

        if len(self._close_hist) >= int(self.config.lookback_std) and len(self._low_hist) >= int(
            self.config.lookback_std
        ):
            pd = int(self.config.lookback_std)
            highest_close = max(list(self._close_hist)[-pd:])
            wvf = 0.0 if highest_close == 0.0 else ((highest_close - low) / highest_close) * 100.0
            self._wvf_hist.append(wvf)

            if len(self._wvf_hist) >= int(self.config.bollinger_length):
                wvf_seq = list(self._wvf_hist)[-int(self.config.bollinger_length) :]
                mid = sum(wvf_seq) / len(wvf_seq)
                variance = sum((x - mid) ** 2 for x in wvf_seq) / len(wvf_seq)
                stdev = variance**0.5
                upper_band = mid + float(self.config.bollinger_mult) * stdev
            else:
                upper_band = float("inf")

            if len(self._wvf_hist) >= int(self.config.percentile_lookback):
                window = list(self._wvf_hist)[-int(self.config.percentile_lookback) :]
                range_high = max(window) * float(self.config.highest_percentile)
            else:
                range_high = float("inf")

            spike = wvf >= upper_band or wvf >= range_high
            current_state = 1 if spike else 0
            if is_flat:
                self._vix_state = max(current_state, self._prev_vix_state)
            else:
                self._vix_state = current_state

            self._linreg_hist.append(wvf)
            if len(self._linreg_hist) >= int(self.config.linreg_length):
                val = _linreg(self._linreg_hist, 0)
                linreg_color = self._linreg_color(val, self._prev_linreg)
                self._prev_linreg = val

                if not is_flat and self.atr.initialized:
                    candidate = close - float(self.config.atr_multiplier) * self.atr.value
                    prior_stop = self._stop_price if self._stop_price > 0.0 else candidate
                    stop_price = max(candidate, prior_stop)
                elif not is_flat and self._stop_price > 0.0:
                    stop_price = self._stop_price
                # else while flat: keep lowest(initial_stop_bar) seed

                if is_flat and self._vix_state == 1 and linreg_color == "lime":
                    long_entry = True

                if not is_flat:
                    if self.config.consider_vixfix_close and linreg_color in ("orange", "red"):
                        exit_long = True
                    elif (
                        self.config.wait_for_close_before_stop
                        and linreg_color == "green"
                        and close < stop_price
                    ):
                        exit_long = True
                    elif (
                        not self.config.wait_for_close_before_stop
                        and linreg_color == "green"
                        and low <= stop_price
                    ):
                        exit_long = True

        self._prev_vix_state = self._vix_state
        self._prev_linreg_color = linreg_color
        return long_entry, exit_long, stop_price, linreg_color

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
        self.atr.reset()
        self._close_hist.clear()
        self._low_hist.clear()
        self._initial_low_hist.clear()
        self._wvf_hist.clear()
        self._linreg_hist.clear()
        self._prev_linreg = None
        self._prev_linreg_color = "gray"
        self._vix_state = self._prev_vix_state = 0
        self._stop_price = 0.0
        self._exit_pending = False
