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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "fractal-channel-dip-long"


class FractalChannelDipLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    extreme_window: PositiveInt = 2
    volume_ma_period: PositiveInt = 2
    long_stop_pct: PositiveFloat = 0.01
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FractalChannelDipLong(Strategy):
    """Long-only fractal bottom dip with top-fractal exit.

    FMZ index 3026 (Adaptive-Volatility-Breakout-Trading-Strategy.md). Executable
    Pine is long-only: enter when filtered bottom fractal fires, open is below the
    volume-fractal down level (fractaldown), and dip size >= long_stop_pct (a fraction;
    class default 0.01, preset 0.02); exit when filtered top fractal fires with open above
    fractalup. Despite its source name ``long_stop_pct`` is an entry dip threshold, not a
    stop. Bill-Williams fractal filter and zigzag plots are display-only. Source backtest
    period 1h.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the source) is
    measured from the actual average entry price (``avg_px_open``) on completed bars, so it
    is rebuilt after a restart; a hit cancels open orders and latches reduce-only closing
    until flat with nothing pending.

    Changelog 2026-08-13: entry dip level uses Pine fractaldown tracker (not botf
    center low); exit uses topf with open > fractalup (Pine Signal_Test_OUT_TEMP).
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch; no same-bar re-entry after a top-fractal exit.
    """

    def __init__(self, config: FractalChannelDipLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.0001 <= config.long_stop_pct < 1:
            raise ValueError("long_stop_pct must be at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._volume_ma = SimpleMovingAverage(config.volume_ma_period)
        self._highs: deque[float] = deque(maxlen=8)
        self._lows: deque[float] = deque(maxlen=8)
        self._volumes: deque[float] = deque(maxlen=8)
        self._vol_ma_hist: deque[float | None] = deque(maxlen=8)
        self._fractaldown = 0.0
        self._fractalup = 0.0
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
            self._update(bar=data, evaluate=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._update(bar=bar, evaluate=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and (is_short or self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        ))
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if signals is None or self._has_pending():
            return

        if is_long:
            if signals["exit"]:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if signals["enter"]:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _update(self, *, bar: Bar, evaluate: bool) -> dict | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        volume = float(bar.volume) if bar.volume is not None else 0.0
        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        self._volume_ma.update_raw(volume)
        vol_ma = float(self._volume_ma.value) if self._volume_ma.initialized else None
        self._vol_ma_hist.append(vol_ma)

        if len(self._highs) >= 6 and len(self._vol_ma_hist) >= 4:
            lows = list(self._lows)
            highs = list(self._highs)
            vols = list(self._volumes)
            vma = list(self._vol_ma_hist)
            down = (
                lows[-4] < lows[-5]
                and lows[-5] < lows[-6]
                and lows[-3] > lows[-4]
                and lows[-2] > lows[-3]
                and vma[-4] is not None
                and vols[-4] > vma[-4]
            )
            if down:
                self._fractaldown = lows[-4]
            up = (
                highs[-4] > highs[-5]
                and highs[-5] > highs[-6]
                and highs[-3] < highs[-4]
                and highs[-2] < highs[-3]
                and vma[-4] is not None
                and vols[-4] > vma[-4]
            )
            if up:
                self._fractalup = highs[-4]

        if len(self._highs) < 5:
            return None

        highs = list(self._highs)
        lows = list(self._lows)
        regular_top = (
            highs[-5] < highs[-4]
            and highs[-4] < highs[-3]
            and highs[-3] > highs[-2]
            and highs[-2] > highs[-1]
        )
        regular_bot = (
            lows[-5] > lows[-4]
            and lows[-4] > lows[-3]
            and lows[-3] < lows[-2]
            and lows[-2] < lows[-1]
        )
        win = int(self.config.extreme_window)
        center_high = highs[-3]
        center_low = lows[-3]
        topf = regular_top and center_high >= max(highs[-win:])
        botf = regular_bot and center_low <= min(lows[-win:])

        enter = False
        if evaluate and botf and self._fractaldown > 0.0:
            bottom_1 = self._fractaldown
            dip = (bottom_1 - open_) / bottom_1 if bottom_1 > 0.0 else 0.0
            enter = open_ < bottom_1 and dip >= float(self.config.long_stop_pct)

        exit_signal = False
        if evaluate and topf and self._fractalup > 0.0:
            exit_signal = open_ > self._fractalup

        if not evaluate:
            return None
        return {"enter": enter, "exit": exit_signal}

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

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry price (completed bar)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - sl)
        return high * 100.0 >= entry * (100.0 + sl)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
        self._volume_ma.reset()
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._vol_ma_hist.clear()
        self._fractaldown = 0.0
        self._fractalup = 0.0
        self._exit_pending = False
        self._deferred_entry = None
