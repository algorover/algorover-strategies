from __future__ import annotations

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

STRATEGY_SLUG = "lucid-sar-newtrend-flip"


class _LucidSar:
    """Lucid SAR state machine (Pine v4 Lucid SAR Strategy)."""

    def __init__(self, af_initial: float, af_increment: float, af_maximum: float) -> None:
        self._af_initial = af_initial
        self._af_increment = af_increment
        self._af_maximum = af_maximum
        self.uptrend = True
        self.newtrend = False
        self.ep = 0.0
        self.sar = 0.0
        self.af = af_initial
        self._ready = False
        self._prev_uptrend = True
        self._prev_newtrend = False
        self._prev_ep = 0.0
        self._prev_sar = 0.0
        self._prev_af = af_initial
        self._low_m1 = 0.0
        self._low_m2 = 0.0
        self._high_m1 = 0.0
        self._high_m2 = 0.0
        self._bar_index = -1

    def on_bar(self, high: float, low: float) -> None:
        self._bar_index += 1
        if self._bar_index == 0:
            self.ep = high
            self.sar = low
            self._low_m1 = low
            self._high_m1 = high
            return

        self._ready = True
        prev_uptrend = self._prev_uptrend
        prev_newtrend = self._prev_newtrend
        prev_ep = self._prev_ep
        prev_sar = self._prev_sar
        prev_af = self._prev_af

        if prev_uptrend:
            ep = max(high, prev_ep)
        else:
            ep = min(low, prev_ep)

        if prev_newtrend:
            af = self._af_initial
        elif ep != prev_ep:
            af = min(self._af_maximum, prev_af + self._af_increment)
        else:
            af = prev_af

        sar = prev_sar + af * (ep - prev_sar)
        uptrend = prev_uptrend
        newtrend = False

        if prev_uptrend:
            if prev_newtrend:
                sar = max(high, prev_ep)
                ep = min(low, self._low_m1)
            else:
                sar = min(sar, self._low_m1)
                if self._bar_index > 1:
                    sar = min(sar, self._low_m2)
                if sar > low:
                    uptrend = False
                    newtrend = True
                    sar = max(high, prev_ep)
                    ep = min(low, self._low_m1)
                else:
                    uptrend = True
                    newtrend = False
        elif prev_newtrend:
            sar = min(low, prev_ep)
            ep = max(high, self._high_m1)
        else:
            sar = max(sar, self._high_m1)
            if self._bar_index > 1:
                sar = max(sar, self._high_m2)
            if sar < high:
                uptrend = True
                newtrend = True
                sar = min(low, prev_ep)
                ep = max(high, self._high_m1)
            else:
                uptrend = False
                newtrend = False

        self.uptrend = uptrend
        self.newtrend = newtrend
        self.ep = ep
        self.sar = sar
        self.af = af
        self._prev_uptrend = uptrend
        self._prev_newtrend = newtrend
        self._prev_ep = ep
        self._prev_sar = sar
        self._prev_af = af
        self._low_m2 = self._low_m1
        self._high_m2 = self._high_m1
        self._low_m1 = low
        self._high_m1 = high

    def reset(self) -> None:
        self.__init__(self._af_initial, self._af_increment, self._af_maximum)


class LucidSarNewtrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    af_initial: PositiveFloat = 0.02
    af_increment: PositiveFloat = 0.02
    af_maximum: PositiveFloat = 0.2
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class LucidSarNewtrendFlip(Strategy):
    """Lucid SAR uptrend long and newtrend reversal short flip.

    FMZ index 4732 (智能追踪止损策略Intelligent-Trailing-Stop-Loss-Strategy.md).
    Pine: ``strategy.entry`` long every bar in ``uptrend``; short on ``newtrend``
    reversal bars. Bullish reversal sets both flags — port prefers long when
    ``uptrend`` (Pine long entry runs before short). Source ``period: 15m`` →
    ``15-MINUTE-LAST-EXTERNAL``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (replaces balance-based sizing). An
    opposite signal closes the open position reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with no pending orders.
    The added ``stop_loss_pct`` loss exit (not in the source) closes when a completed
    bar breaches the percentage from the actual average entry price. Exits latch
    (cancel open orders, keep closing reduce-only) until actually flat with nothing
    pending; a persisting uptrend may re-enter long on a later bar once flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: LucidSarNewtrendFlipConfig) -> None:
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
        self._engine = _LucidSar(
            float(config.af_initial),
            float(config.af_increment),
            float(config.af_maximum),
        )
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
        side = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if side is None or self._has_pending():
            return
        close = bar.close.as_double()
        if side == OrderSide.BUY and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif side == OrderSide.SELL and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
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

    def _advance(self, bar: Bar, *, trade: bool) -> OrderSide | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._engine.on_bar(high, low)
        if not trade or not self._engine._ready:
            return None
        if self._engine.uptrend:
            return OrderSide.BUY
        if self._engine.newtrend:
            return OrderSide.SELL
        return None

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
        self._engine.reset()
        self._exit_pending = False
        self._deferred_entry = None
