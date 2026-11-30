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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-price-offset-rsi-bracket-flip"


class EmaPriceOffsetRsiBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 68
    rsi_length: PositiveInt = 13
    ema_offset_pct: PositiveFloat = 0.0031
    stop_loss_pct: PositiveFloat = 0.031
    long_rsi_profit: PositiveFloat = 70.0
    short_rsi_profit: PositiveFloat = 28.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaPriceOffsetRsiBracketFlip(Strategy):
    """Price cross offset EMA entries with percent stop and RSI profit exits.

    FMZ index 4634 (指数移动平均与相对强弱指数交叉策略-Exponential-Moving-Average-and-
    Relative-Strength-Index-Crossover-Strategy.md). Long on ``crossover(close, ema+offset)``;
    short on ``crossunder(close, ema-offset)``. While open, percent stop from entry and RSI
    profit at 70/28 (Nautilus RSI scaled ×100). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Pine point offsets/stop converted to ``_pct``
    (2026-08-19 review: 2/20 points → 0.0031%/0.031% at BTC ~64.7k).

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    reversal (or an RSI profit exit followed by an entry on the same bar) closes
    reduce-only first and opens the new side only once the strategy is flat
    with no working orders. The percent stop is measured from the actual
    average fill on completed bars (long low, short high); a stop hit cancels
    orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: EmaPriceOffsetRsiBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.0001, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_buy_level: float | None = None
        self._prev_sell_level: float | None = None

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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        closing = False
        if not self._exit_pending and (is_long or is_short):
            entry = self._average_fill()
            if entry is None or self._stop_hit(entry, long=is_long, high=high, low=low):
                # No usable average fill (e.g. unreconciled restart) or stop hit.
                self._exit_pending = True
            elif self._rsi.initialized:
                rsi_scaled = float(self._rsi.value) * 100.0
                if is_long and rsi_scaled >= float(self.config.long_rsi_profit):
                    closing = True
                elif is_short and rsi_scaled <= float(self.config.short_rsi_profit):
                    closing = True

        buy_sig, sell_sig = self._advance(bar, trade=True)
        if self._exit_pending:
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending():
            return
        side: OrderSide | None = None
        if buy_sig and (not is_long or closing):
            side = OrderSide.BUY
        elif sell_sig and (not is_short or closing):
            side = OrderSide.SELL
        if closing or (side is not None and (is_long or is_short)):
            if side is not None:
                self._reverse(side, close)
            else:
                self.close_all_positions(trade_id, reduce_only=True)
        elif side is not None:
            self._enter(side, close)

    def _stop_hit(self, entry: float, *, long: bool, high: float, low: float) -> bool:
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_buy = self._prev_buy_level
        prev_sell = self._prev_sell_level
        self._ema.update_raw(close)
        self._rsi.update_raw(close)
        buy_sig = sell_sig = False
        if self._ema.initialized:
            offset_frac = float(self.config.ema_offset_pct) / 100.0
            ema_val = float(self._ema.value)
            buy_level = ema_val * (1.0 + offset_frac)
            sell_level = ema_val * (1.0 - offset_frac)
            if (
                trade
                and prev_close is not None
                and prev_buy is not None
                and prev_sell is not None
            ):
                buy_sig = prev_close <= prev_buy and close > buy_level
                sell_sig = prev_close >= prev_sell and close < sell_level
            self._prev_buy_level = buy_level
            self._prev_sell_level = sell_level
        self._prev_close = close
        return buy_sig, sell_sig

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the open position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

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

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._rsi.reset()
        self._prev_close = None
        self._prev_buy_level = None
        self._prev_sell_level = None
        self._pending_reversal = None
        self._exit_pending = False
