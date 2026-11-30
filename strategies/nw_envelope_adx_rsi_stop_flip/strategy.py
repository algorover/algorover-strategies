from __future__ import annotations

import math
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "nw-envelope-adx-rsi-stop-flip"


class _RollingSma:
    def __init__(self, length: int) -> None:
        self.length = length
        self._values: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> float | None:
        self._values.append(src)
        if len(self._values) < self.length:
            return None
        self.value = sum(self._values) / self.length
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, value: float) -> float | None:
        if not self._ready:
            self._pending.append(value)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._seed_gains: deque[float] = deque(maxlen=length)
        self._seed_losses: deque[float] = deque(maxlen=length)
        self._previous_close: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.length:
                return None
            self._average_gain = sum(self._seed_gains) / self.length
            self._average_loss = sum(self._seed_losses) / self.length
        else:
            weight = self.length - 1
            self._average_gain = (weight * self._average_gain + gain) / self.length
            self._average_loss = (weight * self._average_loss + loss) / self.length
        if self._average_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._average_gain / self._average_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))
        return self.value

    def reset(self) -> None:
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._previous_close = None
        self._average_gain = None
        self._average_loss = None
        self.value = None


class _DmiAdx:
    def __init__(self, di_length: int, adx_smoothing: int) -> None:
        self._tr = _WilderRma(di_length)
        self._plus = _WilderRma(di_length)
        self._minus = _WilderRma(di_length)
        self._adx = _WilderRma(adx_smoothing)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return
        assert self._prev_low is not None
        assert self._prev_close is not None
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        tr_r = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if tr_r is None or plus_r is None or minus_r is None or tr_r == 0.0:
            return
        self.plus_di = 100.0 * plus_r / tr_r
        self.minus_di = 100.0 * minus_r / tr_r
        denom = self.plus_di + self.minus_di
        dx = 0.0 if denom == 0.0 else 100.0 * abs(self.plus_di - self.minus_di) / denom
        adx = self._adx.update(dx)
        if adx is not None:
            self.adx = adx
            self.initialized = True

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx = 0.0
        self.initialized = False


def _gauss(x: float, h: float) -> float:
    return math.exp(-(x * x) / (h * h * 2.0))


def _nw_estimate(closes: list[float], h: float) -> float | None:
    if len(closes) < 101:
        return None
    coefs = [_gauss(float(i), h) for i in range(101)]
    den = sum(coefs)
    if den <= 0.0:
        return None
    out = sum(closes[-(i + 1)] * coefs[i] for i in range(101)) / den
    return out


class NwEnvelopeAdxRsiStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bandwidth: PositiveFloat = 7.2
    envelope_mult: PositiveFloat = 2.1
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    adx_smoothing: PositiveInt = 14
    rsi_period: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    long_stop_floor_pct: PositiveFloat = 10.0
    long_stop_trail_pct: PositiveFloat = 15.0
    short_stop_ceiling_pct: PositiveFloat = 10.0
    short_stop_trail_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class NwEnvelopeAdxRsiStopFlip(Strategy):
    """Nadaraya-Watson envelope with ADX/RSI confirmation and dynamic stop flip.

    FMZ index 5158 (Nadaraya-Watson-Envelope-Multi-Confirmation-Dynamic-Stop-Loss-Strategy.md).
    Gaussian NW envelope breakout plus ADX trend and RSI momentum confirmation; dynamic
    percent stop trails extreme close. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-20: initial port.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source trailing stop is kept as the loss exit: its extreme
    close starts from the actual average fill (``avg_px_open``, also rebuilt after a
    restart), and a hit cancels open orders and closes reduce-only, latching until flat
    with nothing pending. A net position without a strategy position record is closed
    through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    avg_px_open-anchored trailing stop and exit latch.
    """

    def __init__(self, config: NwEnvelopeAdxRsiStopFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for name in (
            "long_stop_floor_pct", "long_stop_trail_pct",
            "short_stop_ceiling_pct", "short_stop_trail_pct",
        ):
            if not 0.01 <= float(getattr(config, name)) < 100.0:
                raise ValueError(f"{name} must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=101)
        self._abs_err = _RollingSma(100)
        self._upper_sma = _RollingSma(10)
        self._lower_sma = _RollingSma(10)
        self._dmi = _DmiAdx(int(config.adx_length), int(config.adx_smoothing))
        self._rsi = _WilderRsi(int(config.rsi_period))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._stop_level = 0.0
        self._extreme_close: float | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if not in_position:
            self._extreme_close = None
            self._stop_level = 0.0
        stop_hit = in_position and not self._exit_pending and self._trail_stop_hit(
            close, is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return

        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _trail_stop_hit(self, close: float, *, is_long: bool) -> bool:
        """Source dynamic stop on the close, anchored at the actual average fill.

        The extreme close starts from ``avg_px_open`` (also after a restart) and
        trails the most favourable close; a missing strategy record means exit.
        """
        entry = self._strategy_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._extreme_close is None:
            self._extreme_close = entry
        if is_long:
            self._extreme_close = max(self._extreme_close, close)
            floor = close * (1.0 - float(self.config.long_stop_floor_pct) / 100.0)
            trail = self._extreme_close * (1.0 - float(self.config.long_stop_trail_pct) / 100.0)
            self._stop_level = max(trail, floor)
            return close < self._stop_level
        self._extreme_close = min(self._extreme_close, close)
        ceiling = close * (1.0 + float(self.config.short_stop_ceiling_pct) / 100.0)
        trail = self._extreme_close * (1.0 + float(self.config.short_stop_trail_pct) / 100.0)
        self._stop_level = min(trail, ceiling)
        return close > self._stop_level

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._dmi.update(high, low, close)
        self._rsi.update(close)

        out = _nw_estimate(list(self._closes), float(self.config.bandwidth))
        if out is None:
            return None
        abs_err = self._abs_err.update(abs(close - out))
        if abs_err is None:
            return None
        mae = abs_err * float(self.config.envelope_mult)
        upper_raw = out + mae
        lower_raw = out - mae
        upper = self._upper_sma.update(upper_raw)
        lower = self._lower_sma.update(lower_raw)
        if upper is None or lower is None:
            return None

        long_sig = short_sig = False
        if (
            trade
            and self._prev_close is not None
            and self._prev_upper is not None
            and self._prev_lower is not None
            and self._dmi.initialized
            and self._rsi.initialized
            and self._rsi.value is not None
        ):
            adx_ok = self._dmi.adx > float(self.config.adx_threshold)
            strong_up = self._dmi.plus_di > self._dmi.minus_di and adx_ok
            strong_down = self._dmi.minus_di > self._dmi.plus_di and adx_ok
            breakout_up = self._prev_close <= self._prev_upper and close > upper
            breakout_down = self._prev_close >= self._prev_lower and close < lower
            momentum_up = self._rsi.value > float(self.config.rsi_overbought) and adx_ok
            momentum_down = self._rsi.value < float(self.config.rsi_oversold) and adx_ok
            long_sig = strong_up and breakout_up and momentum_up
            short_sig = strong_down and breakout_down and momentum_down

        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig}

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        # The trailing extreme belongs to the closed position only.
        self._extreme_close = None
        self._stop_level = 0.0
        if self._deferred_entry is None:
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
        self._extreme_close = None
        self._stop_level = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
        self._closes.clear()
        self._abs_err.reset()
        self._upper_sma.reset()
        self._lower_sma.reset()
        self._dmi.reset()
        self._rsi.reset()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._stop_level = 0.0
        self._extreme_close = None
        self._exit_pending = False
        self._deferred_entry = None
