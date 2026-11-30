from __future__ import annotations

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
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)

from collections import deque

STRATEGY_SLUG = "htf-rsi-swing-mtf-flip"


class _WilderRsi:
    """Pine ``rsi(source, length)`` on 0–100 scale."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._prev: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []

    def update(self, source: float) -> float | None:
        if self._prev is None:
            self._prev = source
            return None
        change = source - self._prev
        self._prev = source
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.length:
                return None
            self._avg_gain = sum(self._seed_gains) / self.length
            self._avg_loss = sum(self._seed_losses) / self.length
        else:
            self._avg_gain = ((self.length - 1) * self._avg_gain + gain) / self.length
            self._avg_loss = ((self.length - 1) * self._avg_loss + loss) / self.length
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value

    def reset(self) -> None:
        self.value = None
        self._avg_gain = None
        self._avg_loss = None
        self._prev = None
        self._seed_gains.clear()
        self._seed_losses.clear()


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _swing_detection(
    so_hist: deque[float],
    sc_hist: deque[float],
    index: int,
) -> tuple[bool, bool]:
    start = (index * 2) - 1
    if len(so_hist) <= start or len(sc_hist) <= start:
        return False, False
    so = list(so_hist)
    sc = list(sc_hist)
    pivot = len(so) - 1 - index
    swing_point_high = so[pivot]
    swing_point_low = sc[pivot]
    swing_high = True
    swing_low = True
    for i in range(start + 1):
        offset = pivot - index + i
        if offset < 0 or offset >= len(so):
            swing_high = False
            swing_low = False
            break
        if i < index and so[offset] > swing_point_high:
            swing_high = False
        if i > index and so[offset] >= swing_point_high:
            swing_high = False
        if i < index and sc[offset] < swing_point_low:
            swing_low = False
        if i > index and sc[offset] <= swing_point_low:
            swing_low = False
    return swing_high, swing_low


class HtfRsiSwingMtfFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    rsi_length: PositiveInt = 2
    swing_bars_back: PositiveInt = 11
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class HtfRsiSwingMtfFlip(Strategy):
    """HTF RSI swing pivot entries gated by open/close RSI stance.

    FMZ index 5471 (Cross-period-Value-Area-Breakout-Strategy.md). Long on HTF RSI
    swing low when ``rsi(open) > rsi(close)``; short on swing high when
    ``rsi(open) < rsi(close)``. Source HTF ``180`` minutes (Binance unsupported)
    → ``1-HOUR-LAST-EXTERNAL``; chart ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed 1-day signal bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HtfRsiSwingMtfFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        period = int(config.rsi_length)
        self._htf_rsi_open = _WilderRsi(period)
        self._htf_rsi_close = _WilderRsi(period)
        lookback = int(config.swing_bars_back) * 2
        self._so_hist: deque[float] = deque(maxlen=lookback + 5)
        self._sc_hist: deque[float] = deque(maxlen=lookback + 5)
        self._latest_so = 0.0
        self._latest_sc = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (self.signal_bar_type, self.htf_bar_type):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        signals = self._advance_signal(bar, trade=True)
        side = None
        if signals is not None:
            if signals["enter_long"]:
                side = OrderSide.BUY
            elif signals["enter_short"]:
                side = OrderSide.SELL
        self._act(side, bar)

    def _advance_htf(self, bar: Bar) -> None:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        so = self._htf_rsi_open.update(open_px)
        sc = self._htf_rsi_close.update(close)
        if so is None or sc is None:
            return
        self._latest_so = so
        self._latest_sc = sc
        self._so_hist.append(so)
        self._sc_hist.append(sc)

    def _advance_signal(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        if len(self._so_hist) < int(self.config.swing_bars_back) * 2:
            return None
        swing_high, swing_low = _swing_detection(
            self._so_hist,
            self._sc_hist,
            int(self.config.swing_bars_back),
        )
        long_stance = self._latest_so > self._latest_sc
        short_stance = self._latest_so < self._latest_sc
        if not trade:
            return None
        return {
            "enter_long": swing_low and long_stance,
            "enter_short": swing_high and short_stance,
        }

    # --- Strategy Refactor V3 order handling ------------------------------------------

    def _act(self, side: OrderSide | None, bar: Bar) -> None:
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if side is None or self._has_pending():
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record (e.g. after a restart):
            # exit rather than hold it unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        for bar_type in (self.signal_bar_type, self.htf_bar_type):
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._htf_rsi_open.reset()
        self._htf_rsi_close.reset()
        self._so_hist.clear()
        self._sc_hist.clear()
        self._latest_so = 0.0
        self._latest_sc = 0.0
        self._exit_pending = False
        self._deferred_entry = None
