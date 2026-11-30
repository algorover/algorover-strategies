from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-dual-atr-line-stance-flip"


class RsiDualAtrLineStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length_1: PositiveInt = 14
    rsi_length_2: PositiveInt = 21
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiDualAtrLineStanceFlip(Strategy):
    """Dual RSI stance plus ATR threshold line long-short flip.

    FMZ index 5108 (突破均线交易策略Momentum-Breakout-Moving-Average-Trading-Strategy.md).
    Pine compares ``ta.rsi(close, 14)`` vs ``ta.rsi(close, 21)`` (sticky, not
    crossover) and ``close`` vs ``ta.atr(14) * multiplier`` (not a true
    SuperTrend band). Long when fast RSI above slow and close above the ATR
    line; short on the inverse; close on either leg failing. Nautilus RSI is
    0–1 scale (ordering preserved). Source ``period: 1d`` maps to
    ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A leg failure closes the open position reduce-only; an
    opposite full stance on the same bar is deferred until ``on_position_closed`` proves
    the account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not
    in the source) closes reduce-only when a signal bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending; a net position without a strategy position record is
    closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    Changelog 2026-08-20: Fix REAL_BUG — Pine ``ta.atr`` uses Wilder/RMA, not
    Nautilus SIMPLE default. Changelog 2026-08-20: initial port.
    """

    def __init__(self, config: RsiDualAtrLineStanceFlipConfig) -> None:
        super().__init__(config)
        if config.rsi_length_1 == config.rsi_length_2:
            raise ValueError("rsi_length_1 and rsi_length_2 must differ")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi1 = RelativeStrengthIndex(int(config.rsi_length_1), ma_type=MovingAverageType.WILDER)
        self._rsi2 = RelativeStrengthIndex(int(config.rsi_length_2), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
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
        state = self._advance(bar, trade=True)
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
            is_long = is_short = False
        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        exit_long = is_long and (state["rsi_short"] or state["atr_short"])
        exit_short = is_short and (state["rsi_long"] or state["atr_long"])
        side: OrderSide | None = None
        if state["rsi_long"] and state["atr_long"] and not (is_long and not exit_long):
            side = OrderSide.BUY
        elif state["rsi_short"] and state["atr_short"] and not (is_short and not exit_short):
            side = OrderSide.SELL
        if exit_long or exit_short:
            # Close first; any opposite entry opens only once actually flat.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None and not is_long and not is_short:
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
            # Net position without a strategy position record: exit rather than hold unprotected.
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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._rsi1.update_raw(close)
        self._rsi2.update_raw(close)
        self._atr.handle_bar(bar)
        if not self._rsi1.initialized or not self._rsi2.initialized or not self._atr.initialized:
            return None
        rsi1 = float(self._rsi1.value)
        rsi2 = float(self._rsi2.value)
        atr_line = float(self._atr.value) * float(self.config.atr_multiplier)
        rsi_long = rsi1 > rsi2
        rsi_short = rsi1 < rsi2
        atr_long = close > atr_line
        atr_short = close < atr_line
        if not trade:
            return None
        return {
            "rsi_long": rsi_long,
            "rsi_short": rsi_short,
            "atr_long": atr_long,
            "atr_short": atr_short,
        }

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
        self._rsi1.reset()
        self._rsi2.reset()
        self._atr.reset()
        self._exit_pending = False
        self._deferred_entry = None
