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


STRATEGY_SLUG = "killer-coin-range-filter-flip"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class KillerCoinRangeFilterFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    outlier_threshold: PositiveInt = 10
    fast_ma_length: PositiveInt = 50
    slow_ma_length: PositiveInt = 100
    sampling_period: PositiveInt = 50
    range_multiplier: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.42


class KillerCoinRangeFilterFlip(Strategy):
    """Killer Coin liquidity EMA filter combined with range-filter CondIni flip.

    FMZ index 5752 (Advanced-Quantitative-Trend-Capture-Strategy-with-Dynamic-Range-Filter.md).
    Range-filter ``CondIni`` flip entries gated by fast EMA above slow EMA on the latest
    liquidity-spike close (Killer Coin V2). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Pine stop-entry at ``hband``/``lband`` omitted; market flip on signal.
    Review 2026-08-21: fast/slow EMA now update every bar from latest spike close like Pine
    ``ta.ema(array.get(liquidityValues, 0), length)``, not only on the crossover bar.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). A flip against an open position closes it
    reduce-only first and opens only in ``on_position_closed`` once flat with nothing
    pending. The added ``stop_loss_pct`` (not in the source) closes when a completed bar
    breaches that distance from the actual average entry (so it also covers a restart);
    a net position without a strategy position record is closed. Risk exits latch until
    flat with nothing pending.
    """

    def __init__(self, config: KillerCoinRangeFilterFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.fast_ma_length >= config.slow_ma_length:
            raise ValueError("fast_ma_length must be less than slow_ma_length")
        ot = int(config.outlier_threshold)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pml_window: deque[float] = deque(maxlen=ot)
        self._pml_ema: float | None = None
        self._spike_price: float | None = None
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._prev_pml: float | None = None
        self._prev_boundary: float | None = None
        self._prev_src: float | None = None
        self._avrng_ema: float | None = None
        self._ac_ema: float | None = None
        self._filt: float | None = None
        self._upward = 0.0
        self._downward = 0.0
        self._cond_ini = 0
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
        long_entry, short_entry = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        if long_entry and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_entry and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        body = abs(close - open_)
        volume = bar.volume.as_double()
        pml = volume / body if body > 0.0 else volume

        self._pml_window.append(pml)
        ot = int(self.config.outlier_threshold)
        boundary: float | None = None
        if len(self._pml_window) >= ot:
            values = list(self._pml_window)
            mean = sum(values) / ot
            stdev = sqrt(sum((x - mean) ** 2 for x in values) / ot)
            self._pml_ema = _ema_next(self._pml_ema, pml, ot)
            boundary = (self._pml_ema or mean) + stdev

        if (
            boundary is not None
            and self._prev_pml is not None
            and self._prev_boundary is not None
            and self._prev_pml <= self._prev_boundary
            and pml > boundary
        ):
            self._spike_price = close

        if self._spike_price is not None:
            fl = int(self.config.fast_ma_length)
            sl = int(self.config.slow_ma_length)
            self._fast_ema = _ema_next(self._fast_ema, self._spike_price, fl)
            self._slow_ema = _ema_next(self._slow_ema, self._spike_price, sl)

        src = close
        n = int(self.config.sampling_period)
        mult = float(self.config.range_multiplier)
        prev_src = self._prev_src
        if prev_src is not None:
            self._avrng_ema = _ema_next(self._avrng_ema, abs(src - prev_src), n)
            if self._avrng_ema is not None:
                wper = n * 2 - 1
                self._ac_ema = _ema_next(self._ac_ema, self._avrng_ema, wper)

        rf_long = False
        rf_short = False
        if self._ac_ema is not None:
            smrng = self._ac_ema * mult
            prev_filt_lag = self._filt if self._filt is not None else src
            if src > prev_filt_lag:
                filt = prev_filt_lag if (src - smrng) < prev_filt_lag else src - smrng
            else:
                filt = prev_filt_lag if (src + smrng) > prev_filt_lag else src + smrng

            prev_f = self._filt
            if prev_f is not None:
                if filt > prev_f:
                    self._upward += 1.0
                    self._downward = 0.0
                elif filt < prev_f:
                    self._upward = 0.0
                    self._downward += 1.0

            price_moved = prev_src is not None and src != prev_src
            long_cond = price_moved and src > filt and self._upward > 0.0
            short_cond = price_moved and src < filt and self._downward > 0.0
            prev_cond_ini = self._cond_ini
            if long_cond:
                self._cond_ini = 1
            elif short_cond:
                self._cond_ini = -1
            rf_long = long_cond and prev_cond_ini == -1
            rf_short = short_cond and prev_cond_ini == 1
            self._filt = filt

        self._prev_pml = pml
        self._prev_boundary = boundary
        self._prev_src = src

        if not trade:
            return False, False

        ema_ok = (
            self._fast_ema is not None
            and self._slow_ema is not None
            and self._spike_price is not None
        )
        if not ema_ok:
            return False, False
        long_entry = rf_long and self._fast_ema > self._slow_ema
        short_entry = rf_short and self._fast_ema < self._slow_ema
        return long_entry, short_entry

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
        self._pml_window.clear()
        self._pml_ema = None
        self._spike_price = None
        self._fast_ema = None
        self._slow_ema = None
        self._prev_pml = None
        self._prev_boundary = None
        self._prev_src = None
        self._avrng_ema = None
        self._ac_ema = None
        self._filt = None
        self._upward = 0.0
        self._downward = 0.0
        self._cond_ini = 0
        self._exit_pending = False
        self._deferred_entry = None
