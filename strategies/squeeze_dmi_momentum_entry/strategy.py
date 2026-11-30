from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "squeeze-dmi-momentum-entry"


class _WilderRma:
    """Pine ``ta.rma`` / ``rma``: SMA-seed over ``length`` samples, then Wilder."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False

    @property
    def initialized(self) -> bool:
        return self._ready


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def linear_regression_last(values: list[float]) -> float:
    count = len(values)
    mean_x = (count - 1) / 2.0
    offset = values[0]
    deviations = [value - offset for value in values]
    mean_deviation = sum(deviations) / count
    covariance = sum(
        (index - mean_x) * (deviation - mean_deviation)
        for index, deviation in enumerate(deviations)
    )
    variance = sum((index - mean_x) ** 2 for index in range(count))
    slope = covariance / variance
    fitted = mean_deviation + slope * ((count - 1) - mean_x)
    return offset + fitted


class SqueezeDmiMomentumEntryConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    kc_length: PositiveInt = 20
    kc_mult: PositiveFloat = 1.5
    use_true_range: bool = True
    di_length: PositiveInt = 14
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SqueezeDmiMomentumEntry(Strategy):
    """Squeeze-on DMI crossover with momentum histogram entries.

    FMZ index 3087 (基于动量指标的自适应交易策略Adaptive-Trading-Strategy-Based-on-Momentum-Indicators.md).
    Long when squeeze is on, ``+DI`` crosses above ``-DI``, and momentum histogram
    crosses above zero; short symmetrically. Close each side when squeeze turns
    off. Pine plots ADX key level but does not filter entries. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. BB deviation uses ``kc_mult`` in
    Pine (not ``bb_mult``); ported as-is. Managed ``order_fraction`` sizing
    replaces Pine default sizing.

    Changelog 2026-08-13: DMI ``+DI/-DI`` RMA uses SMA-seed Wilder smoothing
    to match Pine ``ta.rma`` (was first-sample seed).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches until flat
    with nothing pending.
    """

    def __init__(self, config: SqueezeDmiMomentumEntryConfig) -> None:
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
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        window = max(int(config.bb_length), int(config.kc_length)) + 4
        self._closes: deque[float] = deque(maxlen=window)
        self._highs: deque[float] = deque(maxlen=window)
        self._lows: deque[float] = deque(maxlen=window)
        self._ranges: deque[float] = deque(maxlen=int(config.kc_length))
        self._dev_samples: deque[float] = deque(maxlen=int(config.kc_length))
        di_len = int(config.di_length)
        self._tr_rma = _WilderRma(di_len)
        self._plus_rma = _WilderRma(di_len)
        self._minus_rma = _WilderRma(di_len)
        self._dmi_seeded = False
        self._prev_high = 0.0
        self._prev_low = 0.0
        self._prev_close = 0.0
        self._prev_plus = 0.0
        self._prev_minus = 0.0
        self._prev_val = 0.0
        self._plus_di = 0.0
        self._minus_di = 0.0
        self._val = 0.0
        self._sqz_on = False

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
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        result = self._advance(bar, trade=True)
        if result is None:
            return None
        long_sig, short_sig, sqz_off = result
        return {"long": long_sig, "short": short_sig, "exit_long": sqz_off, "exit_short": sqz_off}

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_plus = self._plus_di
        prev_minus = self._minus_di
        prev_val = self._val

        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        length = int(self.config.bb_length)
        kc_len = int(self.config.kc_length)
        if len(self._closes) < length or len(self._closes) < kc_len:
            self._update_dmi(high, low, close)
            return None

        closes = list(self._closes)
        basis = sum(closes[-length:]) / length
        variance = sum((value - basis) ** 2 for value in closes[-length:]) / length
        # Pine uses multKC for BB width in this script.
        dev = float(self.config.kc_mult) * sqrt(variance)
        upper_bb = basis + dev
        lower_bb = basis - dev

        ma = sum(closes[-kc_len:]) / kc_len
        if self.config.use_true_range:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        else:
            tr = high - low
        self._ranges.append(tr)
        if len(self._ranges) < kc_len:
            self._update_dmi(high, low, close)
            return None
        rangema = sum(self._ranges) / kc_len
        upper_kc = ma + rangema * float(self.config.kc_mult)
        lower_kc = ma - rangema * float(self.config.kc_mult)
        sqz_on = lower_bb > lower_kc and upper_bb < upper_kc
        sqz_off = lower_bb < lower_kc and upper_bb > upper_kc

        hh = max(list(self._highs)[-kc_len:])
        ll = min(list(self._lows)[-kc_len:])
        mid = (hh + ll) / 2.0
        close_sma = sum(closes[-kc_len:]) / kc_len
        sample = close - (mid + close_sma) / 2.0
        self._dev_samples.append(sample)
        if len(self._dev_samples) < kc_len:
            self._update_dmi(high, low, close)
            return None
        val = linear_regression_last(list(self._dev_samples))

        self._update_dmi(high, low, close)
        self._sqz_on = sqz_on
        self._val = val
        if not trade or not self._dmi_ready():
            return None

        long_sig = sqz_on and crossed_over(prev_plus, prev_minus, self._plus_di, self._minus_di) and crossed_over(prev_val, 0.0, val, 0.0)
        short_sig = sqz_on and crossed_under(prev_plus, prev_minus, self._plus_di, self._minus_di) and crossed_under(prev_val, 0.0, val, 0.0)
        return long_sig, short_sig, sqz_off

    def _update_dmi(self, high: float, low: float, close: float) -> None:
        if not self._dmi_seeded:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            self._dmi_seeded = True
            return
        up = high - self._prev_high
        down = -(low - self._prev_low)
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        trur = self._tr_rma.update(tr)
        plus_r = self._plus_rma.update(plus_dm)
        minus_r = self._minus_rma.update(minus_dm)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if trur is None or plus_r is None or minus_r is None:
            return
        if trur > 0.0:
            self._plus_di = 100.0 * plus_r / trur
            self._minus_di = 100.0 * minus_r / trur

    def _dmi_ready(self) -> bool:
        return (
            self._tr_rma.initialized
            and self._plus_rma.initialized
            and self._minus_rma.initialized
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._ranges.clear()
        self._dev_samples.clear()
        di_len = int(self.config.di_length)
        self._tr_rma = _WilderRma(di_len)
        self._plus_rma = _WilderRma(di_len)
        self._minus_rma = _WilderRma(di_len)
        self._dmi_seeded = False
        self._prev_high = 0.0
        self._prev_low = 0.0
        self._prev_close = 0.0
        self._plus_di = 0.0
        self._minus_di = 0.0
        self._val = 0.0
        self._sqz_on = False
        self._exit_pending = False
        self._deferred_entry = None
