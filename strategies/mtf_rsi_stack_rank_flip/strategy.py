from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


STRATEGY_SLUG = "mtf-rsi-stack-rank-flip"


class MtfRsiStackRankFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf1_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    htf2_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    rsi_period: PositiveInt = 14
    oversold_floor: PositiveFloat = 30.0
    overbought_ceiling: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfRsiStackRankFlip(Strategy):
    """Multi-timeframe RSI stack ranking with directional flip.

    FMZ index 4054 (Multi-Timeframe-RSI-Trading-Strategy.md).
    Long when M15 RSI > H1 > H4 and H4 > 30; short when H1 < H4, M15 < H1, H4 < 70.
    Close long when M15 crosses below H1; close short when M15 crosses above H1.
    Source TFs 15/60/240 → 15-MINUTE / 1-HOUR / 4-HOUR-LAST-EXTERNAL.

    One net position. Opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (``order_fraction``
    0.3 at leverage 1 replaces the source ``notional_fraction`` 0.3). An opposite
    signal closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. Added V3
    loss exit: ``stop_loss_pct`` from the actual average entry (``avg_px_open``) on
    completed bars; a hit, or a net position without a strategy position record,
    cancels open orders and latches reduce-only closing until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    added percent stop from the actual average entry, exit latch.
    """

    def __init__(self, config: MtfRsiStackRankFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf1_bar_type = _derive_bar_type(config.instrument_id, config.htf1_bar_spec)
        self.htf2_bar_type = _derive_bar_type(config.instrument_id, config.htf2_bar_spec)
        period = int(config.rsi_period)
        self._m15_rsi = RelativeStrengthIndex(period, ma_type=MovingAverageType.WILDER)
        self._h1_rsi = RelativeStrengthIndex(period, ma_type=MovingAverageType.WILDER)
        self._h4_rsi = RelativeStrengthIndex(period, ma_type=MovingAverageType.WILDER)
        self._h1_val: float | None = None
        self._h4_val: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (self.signal_bar_type, self.htf1_bar_type, self.htf2_bar_type):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf1_bar_type:
            self._advance_htf1(data)
        elif data.bar_type == self.htf2_bar_type:
            self._advance_htf2(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf1_bar_type:
            self._advance_htf1(bar)
            return
        if bar.bar_type == self.htf2_bar_type:
            self._advance_htf2(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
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
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return

        # Source close rules (M15 versus H1) run before entries on the same bar.
        closing = (signals["close_long"] and is_long) or (signals["close_short"] and is_short)
        if closing:
            is_long = is_short = False

        close = bar.close.as_double()
        if signals["buy"] and not is_long:
            side = OrderSide.BUY
        elif signals["sell"] and not is_short:
            side = OrderSide.SELL
        else:
            if closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if in_position:
            # Close the current position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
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
        """Percent stop from the actual average entry price, checked on completed bars."""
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
        # Scaled by 100 to avoid float boundary misses.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance_htf1(self, bar: Bar) -> None:
        self._h1_rsi.update_raw(bar.close.as_double())
        if self._h1_rsi.initialized:
            self._h1_val = float(self._h1_rsi.value) * 100.0

    def _advance_htf2(self, bar: Bar) -> None:
        self._h4_rsi.update_raw(bar.close.as_double())
        if self._h4_rsi.initialized:
            self._h4_val = float(self._h4_rsi.value) * 100.0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        self._m15_rsi.update_raw(bar.close.as_double())
        if not self._m15_rsi.initialized or self._h1_val is None or self._h4_val is None:
            return None

        m15 = float(self._m15_rsi.value) * 100.0
        h1 = self._h1_val
        h4 = self._h4_val
        floor = float(self.config.oversold_floor)
        ceiling = float(self.config.overbought_ceiling)

        buy = m15 > h1 > h4 and h4 > floor
        sell = h1 < h4 and m15 < h1 and h4 < ceiling
        close_long = m15 < h1
        close_short = m15 > h1

        if not trade:
            return None
        return {"buy": buy, "sell": sell, "close_long": close_long, "close_short": close_short}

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
        for bar_type in (self.signal_bar_type, self.htf1_bar_type, self.htf2_bar_type):
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._m15_rsi.reset()
        self._h1_rsi.reset()
        self._h4_rsi.reset()
        self._h1_val = None
        self._h4_val = None
        self._exit_pending = False
        self._deferred_entry = None
