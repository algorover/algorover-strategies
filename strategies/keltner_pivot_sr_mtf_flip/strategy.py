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
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "keltner-pivot-sr-mtf-flip"


class PineEma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self.value is None:
            self.value = value
            return
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value

    def reset(self) -> None:
        self.value = None


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class KeltnerPivotSrMtfFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "2-HOUR-LAST-EXTERNAL"
    kc_length: PositiveInt = 21
    kc_multiplier: PositiveFloat = 2.0
    pivot_left: PositiveInt = 21
    pivot_right: PositiveInt = 8
    sr_pivot_period: PositiveInt = 10
    sr_loopback: PositiveInt = 150
    sr_channel_width_pct: PositiveFloat = 5.0
    sr_min_strength: PositiveInt = 1
    htf_ma_length: PositiveInt = 20
    ma_short_length: PositiveInt = 5
    ma_long_length: PositiveInt = 30
    atr_exit_length: PositiveInt = 14
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class KeltnerPivotSrMtfFlip(Strategy):
    """Keltner breakout with pivot S/R, HTF MA filter, and MA trend gate.

    FMZ index 4340 (Multi-Channel-Dynamic-Support-Resistance-Keltner-Channel-Strategy.md).
    Long near dynamic support when price breaks Keltner upper, pivot resistance, and 2h SMA;
    short on Keltner lower break below support. Source ``period: 1h`` with HTF ``120`` →
    ``1-HOUR`` signal plus ``2-HOUR`` MA feed. 2026-08-19: refresh ``recentSupport1`` every
    bar (Pine does not gate it on new pivots).

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. The added ``stop_loss_pct`` loss
    exit (not in the source) closes when a completed signal bar breaches the
    percentage from the actual average entry price. Stop exits latch (cancel open
    orders, keep closing reduce-only) until actually flat with nothing pending; no
    entry is taken on that path. An opposite entry signal closes reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit,
    exit latch and close-then-open flip.
    """

    def __init__(self, config: KeltnerPivotSrMtfFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._kc_ema = PineEma(int(config.kc_length))
        self._kc_atr = AverageTrueRange(int(config.kc_length), ma_type=MovingAverageType.WILDER)
        self._ma_short = SimpleMovingAverage(int(config.ma_short_length))
        self._ma_long_base = SimpleMovingAverage(int(config.ma_long_length))
        self._exit_atr = AverageTrueRange(int(config.atr_exit_length), ma_type=MovingAverageType.WILDER)
        self._htf_sma = SimpleMovingAverage(int(config.htf_ma_length))
        self._highs: deque[float] = deque(maxlen=int(config.pivot_left) + int(config.pivot_right) + 5)
        self._lows: deque[float] = deque(maxlen=int(config.pivot_left) + int(config.pivot_right) + 5)
        self._sr_highs: deque[float] = deque(maxlen=320)
        self._sr_lows: deque[float] = deque(maxlen=320)
        self._sr_opens: deque[float] = deque(maxlen=320)
        self._sr_closes: deque[float] = deque(maxlen=320)
        self._pivot_vals: list[float] = []
        self._pivot_locs: list[int] = []
        self._sr_channels: list[float] = [0.0] * 20
        self._bar_index = 0
        self._recent_resistance: float | None = None
        self._recent_support: float | None = None
        self._recent_support1: float | None = None
        self._previous_support1: float | None = None
        self._htf_ma = 0.0
        self._htf_ready = False
        self._entry_price = 0.0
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
        if self.htf_bar_type != self.signal_bar_type:
            self.request_bars(self.htf_bar_type, start=start)
            self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type and self.htf_bar_type != self.signal_bar_type:
            self._htf_sma.update_raw(data.close.as_double())
            if self._htf_sma.initialized:
                self._htf_ma = float(self._htf_sma.value)
                self._htf_ready = True
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type and self.htf_bar_type != self.signal_bar_type:
            self._htf_sma.update_raw(bar.close.as_double())
            if self._htf_sma.initialized:
                self._htf_ma = float(self._htf_sma.value)
                self._htf_ready = True
            return
        if bar.bar_type != self.signal_bar_type:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            pending_before = self._has_pending()
            if self._latch_exit(in_position):
                if not pending_before:
                    # Keep indicators in step; no signal is acted on while exiting.
                    self._advance(bar, trade=False)
                return
        if self._has_pending():
            return
        signals = self._advance(bar, trade=True)
        if signals is not None:
            self._trade(bar.close.as_double(), signals)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool, closing: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            if not closing:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)
        self._entry_price = price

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
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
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
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _pivot_high(self, left: int, right: int) -> float | None:
        if len(self._highs) < left + right + 1:
            return None
        values = list(self._highs)
        pivot_idx = len(values) - 1 - right
        candidate = values[pivot_idx]
        window = values[pivot_idx - left : pivot_idx + right + 1]
        if candidate == max(window):
            return candidate
        return None

    def _pivot_low(self, left: int, right: int) -> float | None:
        if len(self._lows) < left + right + 1:
            return None
        values = list(self._lows)
        pivot_idx = len(values) - 1 - right
        candidate = values[pivot_idx]
        window = values[pivot_idx - left : pivot_idx + right + 1]
        if candidate == min(window):
            return candidate
        return None

    def _update_recent_support1(self, close: float) -> None:
        """Refresh nearest dynamic support; Pine runs this every bar, not only on pivots."""
        previous_support = self._previous_support1
        current_support: float | None = None
        recent_support1: float | None = None
        for i in range(10):
            support = self._sr_channels[i * 2 + 1]
            if support == 0.0:
                continue
            if support < close and (
                recent_support1 is None or abs(close - support) < abs(close - recent_support1)
            ):
                previous_support = current_support
                current_support = support
                recent_support1 = (
                    min(list(self._sr_lows)[-10:])
                    if recent_support1 is None and len(self._sr_lows) >= 10
                    else support
                )
        if recent_support1 is not None:
            self._recent_support1 = recent_support1
            self._previous_support1 = previous_support

    def _update_sr_channels(self, ph: float | None, pl: float | None) -> None:
        if ph is None and pl is None:
            return
        loopback = int(self.config.sr_loopback)
        self._pivot_vals.insert(0, ph if ph is not None else pl)
        self._pivot_locs.insert(0, float(self._bar_index))
        while self._pivot_vals and self._bar_index - int(self._pivot_locs[-1]) > loopback:
            self._pivot_vals.pop()
            self._pivot_locs.pop()

        if not self._sr_highs:
            return
        prd_highest = max(self._sr_highs)
        prd_lowest = min(self._sr_lows)
        cwidth = (prd_highest - prd_lowest) * float(self.config.sr_channel_width_pct) / 100.0
        min_strength = int(self.config.sr_min_strength) * 20
        supres: list[tuple[float, float, float]] = []
        for x in range(len(self._pivot_vals)):
            lo = self._pivot_vals[x]
            hi = lo
            numpp = 0.0
            for y in range(len(self._pivot_vals)):
                cpp = self._pivot_vals[y]
                width = hi - cpp if cpp <= hi else cpp - lo
                if width <= cwidth:
                    if cpp <= hi:
                        lo = min(lo, cpp)
                    else:
                        hi = max(hi, cpp)
                    numpp += 20.0
            strength = numpp
            highs = list(self._sr_highs)
            lows = list(self._sr_lows)
            for y in range(min(loopback, len(highs))):
                h = highs[-1 - y]
                low_v = lows[-1 - y]
                if (h <= hi and h >= lo) or (low_v <= hi and low_v >= lo):
                    strength += 1.0
            supres.append((strength, hi, lo))

        channels: list[tuple[float, float, float]] = []
        remaining = list(supres)
        for _ in range(10):
            best = -1.0
            best_idx = -1
            for idx, item in enumerate(remaining):
                if item[0] > best and item[0] >= min_strength:
                    best = item[0]
                    best_idx = idx
            if best_idx < 0:
                break
            strength, hi, lo = remaining.pop(best_idx)
            channels.append((strength, hi, lo))
            remaining = [
                item
                for item in remaining
                if not (item[1] <= hi and item[1] >= lo or item[2] <= hi and item[2] >= lo)
            ]

        self._sr_channels = [0.0] * 20
        for idx, (_, hi, lo) in enumerate(channels[:10]):
            self._sr_channels[idx * 2] = hi
            self._sr_channels[idx * 2 + 1] = lo

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        self._bar_index += 1
        self._highs.append(high)
        self._lows.append(low)
        self._sr_highs.append(high)
        self._sr_lows.append(low)
        self._sr_opens.append(open_px)
        self._sr_closes.append(close)

        self._kc_ema.update(close)
        self._kc_atr.handle_bar(bar)
        self._ma_short.update_raw(close)
        self._ma_long_base.update_raw(close)
        self._exit_atr.handle_bar(bar)

        left = int(self.config.pivot_left)
        right = int(self.config.pivot_right)
        pivot_high = self._pivot_high(left, right)
        pivot_low = self._pivot_low(left, right)
        if pivot_high is not None:
            self._recent_resistance = pivot_high
        if pivot_low is not None:
            self._recent_support = pivot_low

        prd = int(self.config.sr_pivot_period)
        sr_ph = self._pivot_high(prd, prd) if len(self._highs) >= prd * 2 + 1 else None
        sr_pl = self._pivot_low(prd, prd) if len(self._lows) >= prd * 2 + 1 else None
        self._update_sr_channels(sr_ph, sr_pl)
        self._update_recent_support1(close)

        if (
            not self._kc_ema.initialized
            or not self._kc_atr.initialized
            or not self._ma_short.initialized
            or not self._ma_long_base.initialized
            or not self._exit_atr.initialized
            or not self._htf_ready
            or self._recent_resistance is None
            or self._recent_support is None
        ):
            return None

        kc_basis = float(self._kc_ema.value)
        atr_kc = float(self._kc_atr.value)
        kc_upper = kc_basis + float(self.config.kc_multiplier) * atr_kc
        kc_lower = kc_basis - float(self.config.kc_multiplier) * atr_kc
        atr_exit = float(self._exit_atr.value)
        ma_short = float(self._ma_short.value)
        ma_long = float(self._ma_long_base.value) + atr_exit
        htf_ma = self._htf_ma

        entry_long = close > kc_upper and close > self._recent_resistance and close > htf_ma
        exit_long = close < self._recent_resistance - 1.5 * atr_kc
        entry_short = close < kc_lower and close < self._recent_support and close < htf_ma + atr_kc
        exit_short = close > self._recent_support + atr_kc

        if not trade:
            return None
        return {
            "close": close,
            "entry_long": entry_long,
            "exit_long": exit_long,
            "entry_short": entry_short,
            "exit_short": exit_short,
            "ma_short": ma_short,
            "ma_long": ma_long,
            "atr_exit": atr_exit,
        }

    def _trade(self, close: float, signals: dict) -> None:
        entry_long = signals["entry_long"]
        exit_long = signals["exit_long"]
        entry_short = signals["entry_short"]
        exit_short = signals["exit_short"]
        ma_short = signals["ma_short"]
        ma_long = signals["ma_long"]
        atr_exit = signals["atr_exit"]
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        closing = False
        if is_long:
            pos = self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
            if pos:
                self._entry_price = float(pos[0].avg_px_open)
        exit_price = self._entry_price * 0.99 if self._entry_price > 0.0 else 0.0

        near_support = False
        if self._recent_support1 is not None:
            rs1 = self._recent_support1
            near_support = close <= rs1 + close * 0.01 or close >= rs1 - close * 0.0075

        long_open = is_long
        if is_long and ((ma_short < ma_long + 3.0 * atr_exit) or close < exit_price) and exit_long:
            self.close_all_positions(trade_id, reduce_only=True)
            closing = True
            is_long = False

        if (
            self.config.allow_long
            and not is_long
            and self._recent_support1 is not None
            and near_support
            and ma_short > ma_long
            and entry_long
        ):
            # A same-bar long exit is still open until filled: defer the re-entry as well.
            reopen_after_close = is_short or closing
            self._stage(OrderSide.BUY, close, opposite_open=reopen_after_close, closing=closing)
            if not reopen_after_close:
                self._entry_price = close

        if self.config.allow_short and entry_short and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=long_open, closing=closing)
            if not long_open:
                self._entry_price = close
        elif is_short and exit_short:
            self.close_all_positions(trade_id, reduce_only=True)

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
        if self.htf_bar_type != self.signal_bar_type:
            self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._kc_ema.reset()
        self._kc_atr.reset()
        self._ma_short.reset()
        self._ma_long_base.reset()
        self._exit_atr.reset()
        self._htf_sma.reset()
        self._highs.clear()
        self._lows.clear()
        self._sr_highs.clear()
        self._sr_lows.clear()
        self._sr_opens.clear()
        self._sr_closes.clear()
        self._pivot_vals.clear()
        self._pivot_locs.clear()
        self._sr_channels = [0.0] * 20
        self._bar_index = 0
        self._recent_resistance = None
        self._recent_support = None
        self._recent_support1 = None
        self._previous_support1 = None
        self._htf_ma = 0.0
        self._htf_ready = False
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
