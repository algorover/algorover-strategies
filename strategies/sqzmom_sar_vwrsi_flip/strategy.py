from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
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


STRATEGY_SLUG = "sqzmom-sar-vwrsi-flip"


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._closes: deque[float] = deque(maxlen=2)
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._remember(high, low, close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start

        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows)
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs)
        self.value = sar
        self._remember(high, low, close)
        return sar

    def _remember(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self.value = None
        self._extreme = 0.0
        self._acceleration = self._start
        self._below = True


class _WiMa:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._initialized = False

    def update(self, src: float) -> float:
        if not self._initialized:
            self.value = src
            self._initialized = True
        else:
            self.value = (src + self.value * (self.length - 1)) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._initialized = False


def linear_regression_last(values: list[float]) -> float:
    count = len(values)
    mean_x = (count - 1) / 2.0
    mean_y = sum(values) / count
    denom = sum((i - mean_x) ** 2 for i in range(count))
    slope = sum((i - mean_x) * (v - mean_y) for i, v in enumerate(values)) / denom
    return mean_y + slope * ((count - 1) - mean_x)


class SqzmomSarVwrsiFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 85
    bb_multiplier: PositiveFloat = 2.1
    kc_length: PositiveInt = 38
    kc_multiplier: PositiveFloat = 2.0
    sar_start: PositiveFloat = 0.73
    sar_increment: PositiveFloat = 0.5
    sar_maximum: PositiveFloat = 0.06
    rsi_length: PositiveInt = 22
    rsi_center: PositiveInt = 45
    trade_window_start: str = "2018-01-01T00:00:00+00:00"
    trade_window_end: str = "2222-12-31T23:59:59+00:00"
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class SqzmomSarVwrsiFlip(Strategy):
    """Squeeze momentum + volume-weighted RSI + SAR stance flip entries.

    FMZ index 4128 (Dual-Laser-Trend-seeking-Strategy.md). Pine ``longCondition0`` /
    ``shortCondition0`` on combined SMI, VW-RSI, and SAR filters after stance flip.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Implements Pine ``testPeriod`` date
    window.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches until flat
    with nothing pending.
    """

    def __init__(self, config: SqzmomSarVwrsiFlipConfig) -> None:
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
        bb_len = int(config.bb_length)
        kc_len = int(config.kc_length)
        self._closes: deque[float] = deque(maxlen=max(bb_len, kc_len) + 2)
        self._highs: deque[float] = deque(maxlen=kc_len + 2)
        self._lows: deque[float] = deque(maxlen=kc_len + 2)
        self._ranges: deque[float] = deque(maxlen=kc_len)
        self._linreg_inputs: deque[float] = deque(maxlen=kc_len)
        self._prev_close: float | None = None
        self._prev_val: float | None = None
        self._sar = _ParabolicSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        self._rsi_up = _WiMa(int(config.rsi_length))
        self._rsi_dn = _WiMa(int(config.rsi_length))
        self._prev_fv: float | None = None
        self._cond_ini_long = 0
        self._cond_ini_short = 0
        self._window_start = datetime.fromisoformat(config.trade_window_start)
        self._window_end = datetime.fromisoformat(config.trade_window_end)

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
        if not self._in_trade_window(bar):
            # Outside the Pine testPeriod window: no indicator update and no entry.
            return None
        result = self._advance(bar, trade=True)
        if result is None:
            return None
        return {"long": result["long_entry"], "short": result["short_entry"],
                "exit_long": False, "exit_short": False}

    def _in_trade_window(self, bar: Bar) -> bool:
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return self._window_start <= dt <= self._window_end

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_val = self._prev_val

        if self._prev_close is not None:
            bar_range = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        else:
            bar_range = high - low
        self._prev_close = close
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._ranges.append(bar_range)

        bb_len = int(self.config.bb_length)
        kc_len = int(self.config.kc_length)
        if len(self._closes) < bb_len or len(self._ranges) < kc_len:
            return None

        bb_closes = list(self._closes)[-bb_len:]
        basis = sum(bb_closes) / bb_len
        dev = sqrt(sum((x - basis) ** 2 for x in bb_closes) / bb_len)
        upper_bb = basis + float(self.config.bb_multiplier) * dev
        lower_bb = basis - float(self.config.bb_multiplier) * dev

        kc_closes = list(self._closes)[-kc_len:]
        kc_highs = list(self._highs)[-kc_len:]
        kc_lows = list(self._lows)[-kc_len:]
        ma = sum(kc_closes) / kc_len
        range_ma = sum(self._ranges) / kc_len
        upper_kc = ma + range_ma * float(self.config.kc_multiplier)
        lower_kc = ma - range_ma * float(self.config.kc_multiplier)

        sqz_on = lower_bb > lower_kc and upper_bb < upper_kc
        sqz_off = lower_bb < lower_kc and upper_bb > upper_kc
        no_sqz = not sqz_on and not sqz_off

        highest = max(kc_highs)
        lowest = min(kc_lows)
        center = ((highest + lowest) / 2.0 + sum(kc_closes) / kc_len) / 2.0
        self._linreg_inputs.append(close - center)
        if len(self._linreg_inputs) < kc_len:
            return None
        val = linear_regression_last(list(self._linreg_inputs))

        sar_val = self._sar.update(high, low, close)
        rsi_v = self._rsi_volume(close, volume)
        if sar_val is None or rsi_v is None or prev_val is None:
            self._prev_val = val
            return None

        smi_long = val > 0.0 and val > prev_val and not no_sqz
        smi_short = val < 0.0 and val < prev_val and not no_sqz
        rsi_long = rsi_v > float(self.config.rsi_center)
        rsi_short = rsi_v < float(self.config.rsi_center)
        sar_long = sar_val < close
        sar_short = sar_val > close

        long_cond = smi_long and rsi_long and sar_long
        short_cond = smi_short and rsi_short and sar_short

        prev_cond_ini_long = self._cond_ini_long
        prev_cond_ini_short = self._cond_ini_short
        self._cond_ini_long = 1 if long_cond else (-1 if short_cond else self._cond_ini_long)
        self._cond_ini_short = 1 if long_cond else (-1 if short_cond else self._cond_ini_short)

        long_entry = short_entry = False
        if trade:
            long_entry = long_cond and prev_cond_ini_long == -1
            short_entry = short_cond and prev_cond_ini_short == 1

        self._prev_val = val
        if not trade:
            return None
        return {"long_entry": long_entry, "short_entry": short_entry}

    def _rsi_volume(self, fv: float, volume: float) -> float | None:
        if self._prev_fv is None:
            self._prev_fv = fv
            return None
        delta = abs(fv - self._prev_fv)
        up = delta * volume if fv > self._prev_fv else 0.0
        dn = delta * volume if fv < self._prev_fv else 0.0
        self._prev_fv = fv
        upt = self._rsi_up.update(up)
        dnt = self._rsi_dn.update(dn)
        total = upt + dnt
        if total == 0.0:
            return 50.0
        return 100.0 * upt / total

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
        self._linreg_inputs.clear()
        self._prev_close = None
        self._prev_val = None
        self._sar.reset()
        self._rsi_up.reset()
        self._rsi_dn.reset()
        self._prev_fv = None
        self._cond_ini_long = 0
        self._cond_ini_short = 0
        self._exit_pending = False
        self._deferred_entry = None
