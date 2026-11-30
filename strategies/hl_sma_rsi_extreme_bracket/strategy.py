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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "hl-sma-rsi-extreme-bracket"


class HlSmaRsiExtremeBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 5
    rsi_length: PositiveInt = 5
    rsi_oversold: float = 10.0
    rsi_overbought: float = 80.0
    take_profit_pct: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 0.8
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HlSmaRsiExtremeBracket(Strategy):
    """High/low SMA channel breakout with RSI extreme filter and percent brackets.

    FMZ index 3171 — Dual-Moving-Average-Strategy.md. Executable Pine: SMA(high,5)
    and SMA(low,5) channel; long when ``close`` above both bands and ``RSI > 80``;
    short when below both and ``RSI < 10``. London session and daily risk caps in
    narrative are commented out in Pine. Pine ``strategy.exit`` tick profit=150 /
    loss=80 mapped to percent brackets for crypto perps. Bar TF: source ``period: 1h``
    → ``1-HOUR-LAST-EXTERNAL``. Managed ``order_fraction`` replaces fixed qty.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite signal closes the open
    position reduce-only first and opens the new side (arming its brackets) only once
    ``on_position_closed`` proves the account flat with no pending orders. The
    existing percent stop/target fixed at entry is kept as the loss exit; a hit
    cancels orders and latches reduce-only closes until actually flat, with no entry
    on that path. After a restart without recorded brackets, the stop/target are
    rebuilt from the actual average fill.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart bracket rebuild.
    """

    def __init__(self, config: HlSmaRsiExtremeBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        if not 0.0 < config.take_profit_pct < 100.0:
            raise ValueError("take_profit_pct must be in (0, 100)")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma_high = SimpleMovingAverage(int(config.ma_length))
        self._ma_low = SimpleMovingAverage(int(config.ma_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_price <= 0.0:
            # Restart without recorded brackets: rebuild them from the actual average fill.
            average = self._average_fill()
            if average is None:
                self._exit_pending = True
            else:
                self._set_brackets(entry=average, long=is_long)
        hit = in_position and self._bracket_hit(high, low, is_long=is_long)
        if self._exit_pending or hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending() or long_sig == short_sig:
            return
        side = OrderSide.BUY if long_sig else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._clear_brackets()
        deferred = self._deferred_entry
        self._deferred_entry = None
        if deferred is None or self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*deferred)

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

    def _average_fill(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        for position in positions:
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ma_high.update_raw(high)
        self._ma_low.update_raw(low)
        self._rsi.update_raw(close)
        long_sig = short_sig = False
        if (
            trade
            and self._ma_high.initialized
            and self._ma_low.initialized
            and self._rsi.initialized
        ):
            ma_h = float(self._ma_high.value)
            ma_l = float(self._ma_low.value)
            rsi = float(self._rsi.value)
            long_sig = (
                close > ma_h
                and close > ma_l
                and rsi > float(self.config.rsi_overbought)
            )
            short_sig = (
                close < ma_h
                and close < ma_l
                and rsi < float(self.config.rsi_oversold)
            )
        return long_sig, short_sig

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if is_long:
            stop_hit = self._stop_price > 0.0 and low <= self._stop_price
            tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
            return stop_hit or tp_hit
        stop_hit = self._stop_price > 0.0 and high >= self._stop_price
        tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
        return stop_hit or tp_hit

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        tp_ratio = float(self.config.take_profit_pct) / 100.0
        sl_ratio = float(self.config.stop_loss_pct) / 100.0
        self._entry_price = entry
        if long:
            self._take_profit_price = entry * (1.0 + tp_ratio)
            self._stop_price = entry * (1.0 - sl_ratio)
        else:
            self._take_profit_price = entry * (1.0 - tp_ratio)
            self._stop_price = entry * (1.0 + sl_ratio)

    def _clear_brackets(self) -> None:
        self._entry_price = self._stop_price = self._take_profit_price = 0.0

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
            self._set_brackets(entry=price, long=side == OrderSide.BUY)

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
        self._ma_high.reset()
        self._ma_low.reset()
        self._rsi.reset()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
