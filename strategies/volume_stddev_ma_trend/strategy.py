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

STRATEGY_SLUG = "volume-stddev-ma-trend"


class VolumeStddevMaTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 40
    nlow: PositiveInt = 5
    factor: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class VolumeStddevMaTrend(Strategy):
    """Volume stddev gate with SMA price-trend long/short flips.

    FMZ index 3003 (基于交易量标准差的趋势追踪策略Trading-Strategy-Based-on-Standard-Deviation-of-Trading-Volume.md).
    Executable Pine with ``options=1``: enter long when ``mavg > mavg[1]`` and ``vavgn > lowlimit``,
    short on the opposite slope with the same volume gate; close long when ``mavg < mavg[1]`` and
    close short when ``mavg > mavg[1]``. The ``uplimit`` input is plot-only. ``notional_fraction``
    replaces Pine default sizing.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    Added loss exit (not in the source): a completed-bar breach of ``stop_loss_pct`` from
    the actual average fill (``avg_px_open``) cancels open orders and closes reduce-only
    through a persistent latch until flat with nothing pending; a position without a
    strategy record is closed the same way.
    An opposite signal closes first and opens the new side only after
    ``on_position_closed`` proves the account flat with nothing pending.
    """

    def __init__(self, config: VolumeStddevMaTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        maxlen = int(config.length)
        self._adjvol_history: deque[float] = deque(maxlen=maxlen)
        self._close_history: deque[float] = deque(maxlen=max(2, maxlen // 2))
        self._prev_adjvol: float | None = None
        self._savevol = 0.0
        self._prev_vsd = 0.0
        self._prev_mavg: float | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        want_long, want_short, close_long, close_short = signals
        if want_long and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif want_short and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)
        elif close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif close_short and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool] | None:
        volume = bar.volume.as_double()
        close = bar.close.as_double()

        if volume != 0.0:
            self._savevol = volume
            adjvol = volume
        else:
            adjvol = self._savevol

        if adjvol > 2.0 * self.config.factor * self._prev_vsd:
            adjvol = self._savevol
        elif self._prev_adjvol is not None:
            adjvol = self._prev_adjvol

        self._adjvol_history.append(adjvol)
        self._close_history.append(close)
        self._prev_adjvol = adjvol

        mavg_len = max(2, int(self.config.length) // 2)
        if len(self._adjvol_history) < int(self.config.length) or len(self._close_history) < mavg_len:
            if len(self._adjvol_history) >= 2:
                mean = sum(self._adjvol_history) / len(self._adjvol_history)
                var = sum((x - mean) ** 2 for x in self._adjvol_history) / len(self._adjvol_history)
                self._prev_vsd = var**0.5
            return None

        vavg = sum(self._adjvol_history) / len(self._adjvol_history)
        mean = sum(self._adjvol_history) / len(self._adjvol_history)
        var = sum((x - mean) ** 2 for x in self._adjvol_history) / len(self._adjvol_history)
        vsd = var**0.5
        self._prev_vsd = vsd
        recent = list(self._adjvol_history)[-int(self.config.nlow) :]
        vavgn = sum(recent) / len(recent)
        lowlimit = vavg - self.config.factor * vsd
        closes = list(self._close_history)[-mavg_len:]
        mavg = sum(closes) / len(closes)
        prev_mavg = self._prev_mavg
        self._prev_mavg = mavg
        if prev_mavg is None:
            return None

        volume_ok = vavgn > lowlimit
        long_entry = mavg > prev_mavg and volume_ok
        short_entry = mavg < prev_mavg and volume_ok
        close_long = mavg < prev_mavg
        close_short = mavg > prev_mavg
        return long_entry, short_entry, close_long, close_short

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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._adjvol_history.clear()
        self._close_history.clear()
        self._prev_adjvol = None
        self._savevol = 0.0
        self._prev_vsd = 0.0
        self._prev_mavg = None
