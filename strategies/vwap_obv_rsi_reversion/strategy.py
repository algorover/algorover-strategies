from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "vwap-obv-rsi-reversion"


def _vw_mean(prices: deque[float], volumes: deque[float]) -> float | None:
    w_sum = sum(volumes)
    if w_sum <= 0.0:
        return None
    return sum(p * v for p, v in zip(prices, volumes, strict=True)) / w_sum


def _vw_avg_dev(prices: deque[float], volumes: deque[float], mean: float) -> float | None:
    w_sum = sum(volumes)
    if w_sum <= 0.0:
        return None
    return sum(v * abs(p - mean) for p, v in zip(prices, volumes, strict=True)) / w_sum


class _ObvRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._obv = 0.0
        self._prev_close: float | None = None
        self._prev_obv: float | None = None
        self._up = 0.0
        self._down = 0.0
        self._count = 0
        self._ready = False

    def update(self, close: float, volume: float) -> float | None:
        if self._prev_close is not None:
            change = close - self._prev_close
            if change > 0.0:
                self._obv += volume
            elif change < 0.0:
                self._obv -= volume
        self._prev_close = close

        if self._prev_obv is None:
            self._prev_obv = self._obv
            return None

        obv_change = self._obv - self._prev_obv
        gain = max(obv_change, 0.0)
        loss = max(-obv_change, 0.0)
        if not self._ready:
            self._up += gain
            self._down += loss
            self._count += 1
            if self._count < self._period:
                self._prev_obv = self._obv
                return None
            self._up /= self._period
            self._down /= self._period
            self._ready = True
        else:
            self._up = (self._up * (self._period - 1) + gain) / self._period
            self._down = (self._down * (self._period - 1) + loss) / self._period

        self._prev_obv = self._obv
        if self._down == 0.0:
            return 100.0 if self._up > 0.0 else 0.0
        if self._up == 0.0:
            return 0.0
        return 100.0 - (100.0 / (1.0 + self._up / self._down))

    def reset(self) -> None:
        self._obv = 0.0
        self._prev_close = self._prev_obv = None
        self._up = self._down = 0.0
        self._count = 0
        self._ready = False


class VwapObvRsiReversionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vwap_length: PositiveInt = 60
    dev_multiplier: PositiveFloat = 3.0
    obv_rsi_period: PositiveInt = 5
    rsi_oversold: PositiveFloat = 30.0
    rsi_overbought: PositiveFloat = 70.0
    stop_pct: PositiveFloat = 0.6
    cooldown_bars: PositiveInt = 10
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VwapObvRsiReversion(Strategy):
    """VWAP average-deviation bands with OBV RSI mean reversion.

    FMZ index 2938 Pine: long when ``close <= lower_dev_3`` and OBV RSI is at or
    below the lower level; short when ``close >= upper_dev_3`` and OBV RSI is at
    or above the upper level. Exits on VWAP basis cross or 0.6% adverse move.
    Pine ``strategy.entry(..., stop=...)`` offsets become signal-bar market entries;
    table / EMA trend filters are omitted. V3: ``order_fraction`` of initial capital x
    leverage under the Runtime exposure cap replaces margin sizing; an entry signalled
    on an exit bar opens only once flat; the stop latches reduce-only closes and is
    rebuilt from the actual average fill after a restart.

    2026-08-12: Cooldown matches Pine ``lastEntryBar < bar_index - 10`` (strictly
    more than ``cooldown_bars`` bars since the last entry), not ``>=``.
    """

    def __init__(self, config: VwapObvRsiReversionConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_pct < 100.0:
            raise ValueError("stop_pct must be in [0.01, 100.0)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hist = int(config.vwap_length)
        self._closes: deque[float] = deque(maxlen=hist)
        self._volumes: deque[float] = deque(maxlen=hist)
        self._obv_rsi = _ObvRsi(int(config.obv_rsi_period))
        self._prev_close: float | None = None
        self._prev_basis: float | None = None
        self._anchor = 0.0
        self._last_entry_bar = -10_000
        self._bar_index = 0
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
        bands = self._advance(bar, trade=True)
        if self._guard(bar) or bands is None or self._has_pending():
            return
        close = bar.close.as_double()
        basis, lower_dev_3, upper_dev_3, obv_rsi = bands
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        was_open = is_long or is_short
        if is_long:
            basis_cross = (
                self._prev_close is not None
                and self._prev_basis is not None
                and self._prev_close <= self._prev_basis
                and close > basis
            )
            if basis_cross:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._on_flat()
                is_long = False
        if is_short:
            basis_cross = (
                self._prev_close is not None
                and self._prev_basis is not None
                and self._prev_close >= self._prev_basis
                and close < basis
            )
            if basis_cross:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._on_flat()
                is_short = False
        if not is_long and not is_short:
            cooldown_ok = self._bar_index - self._last_entry_bar > int(self.config.cooldown_bars)
            long_ok = close <= lower_dev_3 and obv_rsi <= float(self.config.rsi_oversold)
            short_ok = close >= upper_dev_3 and obv_rsi >= float(self.config.rsi_overbought)
            side = None
            if long_ok and cooldown_ok:
                side = OrderSide.BUY
            elif short_ok and cooldown_ok:
                side = OrderSide.SELL
            if side is not None:
                self._last_entry_bar = self._bar_index
                if was_open:
                    # The exit was submitted above; open once the position is closed.
                    self._deferred_entry = (side, close)
                else:
                    self._open(side, close)
        self._prev_close = close
        self._prev_basis = basis

    def _guard(self, bar: Bar) -> bool:
        """V3 exit latch and loss exit; True means the bar is consumed by the exit path."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return True
        if (is_long or is_short) and self._stop_hit(bar, is_long=is_long):
            self._latch_exit(True)
            return True
        return False

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source close-based stop from the entry signal close; after a restart it is
        rebuilt from the actual average fill, and a position without a record exits."""
        if self._anchor <= 0.0:
            entry = self._avg_entry()
            if entry is None:
                return True
            self._anchor = entry
        pct = float(self.config.stop_pct)
        close = bar.close.as_double()
        if is_long:
            return close * 100.0 <= self._anchor * (100.0 - pct)
        return close * 100.0 >= self._anchor * (100.0 + pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float, float] | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._volumes.append(volume)
        obv_rsi = self._obv_rsi.update(close, volume)

        if len(self._closes) < int(self.config.vwap_length) or obv_rsi is None:
            if trade:
                self._bar_index += 1
            return None

        mean = _vw_mean(self._closes, self._volumes)
        dev = _vw_avg_dev(self._closes, self._volumes, mean) if mean is not None else None
        if mean is None or dev is None:
            if trade:
                self._bar_index += 1
            return None

        mult = float(self.config.dev_multiplier)
        if trade:
            self._bar_index += 1
        return mean, mean - dev * mult, mean + dev * mult, obv_rsi

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        """Submit one opening market order sized by the shared V3 contract.

        The stop anchors on the signal close, as in the source.
        """
        quantity = self._qty(price)
        if quantity is None:
            return
        self._anchor = price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _on_flat(self) -> None:
        self._anchor = 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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
        """Actual average fill of the open strategy position (None without a record)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._volumes.clear()
        self._obv_rsi.reset()
        self._prev_close = self._prev_basis = None
        self._anchor = 0.0
        self._last_entry_bar = -10_000
        self._bar_index = 0
        self._exit_pending = False
        self._deferred_entry = None
