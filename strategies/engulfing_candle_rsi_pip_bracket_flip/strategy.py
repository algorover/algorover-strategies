from __future__ import annotations

from collections import deque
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "engulfing-candle-rsi-pip-bracket-flip"


class EngulfingCandleRsiPipBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveInt = 70
    rsi_oversold: PositiveInt = 30
    stop_loss_pips: PositiveInt = 20
    take_profit_pips: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class EngulfingCandleRsiPipBracketFlip(Strategy):
    """RSI extreme plus simplified engulfing candle entries with pip brackets.

    FMZ index 5287 (蜡烛包裹RSI交易策略Engulfing-Candle-RSI-Trading-Strategy.md).
    Long when ``bullishCandle`` and RSI oversold on the current or prior two bars;
    short when ``bearishCandle`` and RSI overbought on the current or prior two bars.
    Pine ``strategy.exit`` stop/limit distances use ``mintick * pips`` at entry close.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-20: refresh pip brackets on repeat same-direction signals while
    already in position (Pine re-issues ``strategy.exit`` even when pyramiding blocks
    re-entry).

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders.
    The pip stop/limit bracket is the loss exit; a hit cancels orders and
    latches reduce-only closes until actually flat. A position found without a
    recorded bracket (e.g. after a restart) gets the same pip bracket rebuilt
    from the actual average fill, or is closed reduce-only without a fill price.
    """

    def __init__(self, config: EngulfingCandleRsiPipBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_pips < 1 or config.take_profit_pips < 1:
            raise ValueError("stop_loss_pips and take_profit_pips must be >= 1")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._rsi_oversold_flags: deque[bool] = deque(maxlen=3)
        self._rsi_overbought_flags: deque[bool] = deque(maxlen=3)
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if (is_long or is_short) and self._stop_price <= 0.0 and not self._exit_pending:
            self._rebuild_brackets(long=is_long)
        bracket_hit = (is_long or is_short) and self._bracket_hit(long=is_long, high=high, low=low)
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or bracket_hit:
            self._run_exit_latch(is_long, is_short)
            return
        if not long_sig and not short_sig:
            return

        sl_dist, tp_dist = self._distances()
        if long_sig and is_long:
            self._stop_price = close - sl_dist
            self._take_profit_price = close + tp_dist
            return
        if short_sig and is_short:
            self._stop_price = close + sl_dist
            self._take_profit_price = close - tp_dist
            return
        if self._has_pending():
            return
        if long_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _distances(self) -> tuple[float, float]:
        tick = self.instrument.price_increment.as_double()
        return float(self.config.stop_loss_pips) * tick, float(self.config.take_profit_pips) * tick

    def _set_brackets(self, *, long: bool, reference: float) -> None:
        sl_dist, tp_dist = self._distances()
        if long:
            self._stop_price = reference - sl_dist
            self._take_profit_price = reference + tp_dist
        else:
            self._stop_price = reference + sl_dist
            self._take_profit_price = reference - tp_dist

    def _rebuild_brackets(self, *, long: bool) -> None:
        """Recover a missing bracket from the actual average fill; fail closed without one."""
        average = self._average_fill()
        if average <= 0.0:
            self._exit_pending = True
            return
        self._set_brackets(long=long, reference=average)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._set_brackets(long=side == OrderSide.BUY, reference=price)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        prev_open = self._prev_open
        prev_close = self._prev_close

        self._rsi.update_raw(close)
        long_sig = short_sig = False
        if (
            trade
            and self._rsi.initialized
            and prev_open is not None
            and prev_close is not None
        ):
            rsi_pct = float(self._rsi.value) * 100.0
            oversold = rsi_pct <= float(self.config.rsi_oversold)
            overbought = rsi_pct >= float(self.config.rsi_overbought)
            self._rsi_oversold_flags.append(oversold)
            self._rsi_overbought_flags.append(overbought)

            bullish_candle = close >= prev_open and prev_close < prev_open
            bearish_candle = close <= prev_open and prev_close > prev_open
            rsi_os_recent = any(self._rsi_oversold_flags)
            rsi_ob_recent = any(self._rsi_overbought_flags)
            long_sig = bullish_candle and rsi_os_recent
            short_sig = bearish_candle and rsi_ob_recent
        elif self._rsi.initialized:
            rsi_pct = float(self._rsi.value) * 100.0
            self._rsi_oversold_flags.append(rsi_pct <= float(self.config.rsi_oversold))
            self._rsi_overbought_flags.append(rsi_pct >= float(self.config.rsi_overbought))

        self._prev_open = open_
        self._prev_close = close
        return long_sig, short_sig

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    # ------------------------------------------------------------ order state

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

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self._clear_brackets()
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._open(*pending)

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
        self._rsi.reset()
        self._prev_open = None
        self._prev_close = None
        self._rsi_oversold_flags.clear()
        self._rsi_overbought_flags.clear()
        self._clear_brackets()
        self._pending_reversal = None
        self._exit_pending = False
