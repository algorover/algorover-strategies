from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-aux-zone-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class RsiAuxZoneBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    oversold_level: PositiveFloat = 35.0
    overbought_level: PositiveFloat = 62.0
    stop_loss_pct: PositiveFloat = 10.0
    take_profit_pct: PositiveFloat = 20.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiAuxZoneBracketFlip(Strategy):
    """RSI zone-entry reversal with percent brackets and opposite-zone exits.

    FMZ index 3818 (multiple-auxiliary-RSI-indicator-strategy.md). Default Pine mode
  (``useXRSI``/``useMACD``/``useCRSI`` false): long on ``crossunder(RSI, oversold)``,
    short on ``crossover(RSI, overbought)``; close long on overbought cross, short on
    oversold cross; ``strategy.exit`` at 10% stop and 20% target. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A signal against an open position (including the opposite-zone
    exit that fires with it) closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with nothing pending; brackets are set only for a
    submitted entry. After a restart a position without bracket state gets its percent
    brackets rebuilt from the actual average entry; a net position without a strategy
    position record is closed. Bracket exits latch (cancel orders, reduce-only close) until
    flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: RsiAuxZoneBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_rsi: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._position_side: int = 0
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._has_pending() and not self._exit_pending:
            return

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if risk_hit:
            self._clear_brackets()
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                # Keep the RSI series continuous while the exit completes.
                self._advance(bar, trade=False)
                return
            is_long = is_short = False

        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        close = bar.close.as_double()
        closing = False
        if is_long and signals["close_long"]:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            is_long, closing = False, True
        elif is_short and signals["close_short"]:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            is_short, closing = False, True

        if signals["long"] and self.config.allow_long and not is_long:
            self._open_or_flip(OrderSide.BUY, close, opposite=is_short, closing=closing)
            return

        if signals["short"] and self.config.allow_short and not is_short:
            self._open_or_flip(OrderSide.SELL, close, opposite=is_long, closing=closing)

    def _open_or_flip(self, side: OrderSide, price: float, *, opposite: bool, closing: bool) -> None:
        if closing:
            # A close was just submitted: open only after it fills and nothing is pending.
            self._deferred_entry = (side, price)
        elif opposite:
            self._flip(side, price)
        else:
            self._open(side, price)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        prev_rsi = self._rsi.value if self._rsi.initialized else None
        self._rsi.update_raw(close)
        if not self._rsi.initialized or prev_rsi is None:
            return None

        rsi = float(self._rsi.value) * 100.0
        prev = float(prev_rsi) * 100.0
        oversold = float(self.config.oversold_level)
        overbought = float(self.config.overbought_level)

        rsi_os = _crossed_under(prev, oversold, rsi, oversold)
        rsi_ob = _crossed_over(prev, overbought, rsi, overbought)

        self._prev_rsi = rsi
        if not trade:
            return None

        return {
            "long": rsi_os,
            "short": rsi_ob,
            "close_long": rsi_ob,
            "close_short": rsi_os,
        }

    def _seed_brackets(self, side: OrderSide, entry: float) -> None:
        # Scale by 100 so percent levels do not miss the boundary through float error.
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if side == OrderSide.BUY:
            self._stop_price = entry * (100.0 - sl) / 100.0
            self._take_profit_price = entry * (100.0 + tp) / 100.0
            self._position_side = 1
        else:
            self._stop_price = entry * (100.0 + sl) / 100.0
            self._take_profit_price = entry * (100.0 - tp) / 100.0
            self._position_side = -1
        self._entry_price = entry

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._position_side == 0 or self._entry_price <= 0.0:
            return False
        if self._position_side > 0:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._position_side = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        side = 1 if is_long else -1
        if self._position_side != side or self._entry_price <= 0.0:
            # Restart without bracket state: rebuild the percent brackets from the actual entry.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._seed_brackets(OrderSide.BUY if is_long else OrderSide.SELL, entry)
        return self._bracket_hit(high=high, low=low)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._seed_brackets(side, price)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._rsi.reset()
        self._prev_rsi = None
        self._clear_brackets()
