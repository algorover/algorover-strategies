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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "order-block-momentum-flip"


class OrderBlockMomentumFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ob_periods: PositiveInt = 5
    move_threshold_pct: float = 0.0
    allow_pyramiding: bool = True
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class OrderBlockMomentumFlip(Strategy):
    """Order-block momentum entries with equity-percent take-profit and stop-loss.

    FMZ index 3603 — 基于订单块的动量突破策略The-Order-Block-Momentum-Breakout-Strategy.md.
    Bullish/bearish blocks require a color flip candle plus consecutive same-color follow-through
    and minimum percent move. Exits mirror Pine open-profit ratio checks. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Review 2026-08-17: open-profit uses bar-close ``Price`` (``Position.unrealized_pnl``
    takes Price, not Money); same-direction OB does not add (Pine ``strategy()`` pyramiding defaults to 0);
    ``allow_pyramiding=false`` is flat-only and does not reverse.

    Changelog 2026-09-26: Strategy Refactor V3. One position sized by the shared
    managed capital-fraction decision against the Runtime exposure snapshot
    (``order_fraction`` replaces the account-balance ``notional_fraction``). The
    open-profit ratio is measured against ``initial_capital`` instead of the
    account balance (no balance reads). A reversal closes the old side
    reduce-only first and opens the new side only once flat with nothing
    pending. The source ``stop_loss_pct`` breach, or a position without a
    strategy position record (e.g. after a restart), cancels open orders and
    latches reduce-only closes until flat with no entry on that path.
    """

    def __init__(self, config: OrderBlockMomentumFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lookback = int(config.ob_periods) + 2
        self._opens: deque[float] = deque(maxlen=lookback)
        self._closes: deque[float] = deque(maxlen=lookback)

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        enter_long, enter_short, exit_long, exit_short = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or ((is_long or is_short) and self._loss_exit_required(close)):
            self._latch_exit()
            return

        if (exit_long and is_long) or (exit_short and is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            if enter_long:
                self._apply_ob_entry(OrderSide.BUY, close, is_long=is_long, is_short=is_short)
            elif enter_short:
                self._apply_ob_entry(OrderSide.SELL, close, is_long=is_long, is_short=is_short)

    def _detect_blocks(self) -> tuple[bool, bool]:
        periods = int(self.config.ob_periods)
        if len(self._opens) < periods + 2:
            return False, False
        opens = list(self._opens)
        closes = list(self._closes)
        anchor_open = opens[-(periods + 2)]
        anchor_close = closes[-(periods + 2)]
        recent_opens = opens[-periods - 1 : -1]
        recent_closes = closes[-periods - 1 : -1]
        abs_move = abs(closes[-2] - anchor_close) / anchor_close * 100.0 if anchor_close else 0.0
        rel_move = abs_move >= float(self.config.move_threshold_pct)
        bullish = anchor_close < anchor_open and all(
            recent_closes[i] > recent_opens[i] for i in range(periods)
        ) and rel_move
        bearish = anchor_close > anchor_open and all(
            recent_closes[i] < recent_opens[i] for i in range(periods)
        ) and rel_move
        return bullish, bearish

    def _open_profit_ratio(self, last: float) -> float | None:
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        base = float(self.config.initial_capital)
        last_px = self.instrument.make_price(last)
        unrealized = sum(position.unrealized_pnl(last_px).as_double() for position in positions)
        return unrealized / base

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        self._opens.append(open_px)
        self._closes.append(close)
        bullish, bearish = self._detect_blocks()
        profit_ratio = self._open_profit_ratio(close) if trade else None
        exit_long = exit_short = False
        if profit_ratio is not None:
            tp = float(self.config.take_profit_pct) / 100.0
            sl = float(self.config.stop_loss_pct) / 100.0
            if profit_ratio >= tp:
                exit_long = exit_short = True
            elif profit_ratio <= -sl:
                exit_long = exit_short = True
        if not trade:
            return (False, False, False, False)
        return bullish, bearish, exit_long, exit_short

    def _apply_ob_entry(
        self,
        side: OrderSide,
        price: float,
        *,
        is_long: bool,
        is_short: bool,
    ) -> None:
        want_long = side == OrderSide.BUY
        if self.config.allow_pyramiding:
            if want_long and is_long:
                return
            if (not want_long) and is_short:
                return
            if (want_long and is_short) or ((not want_long) and is_long):
                self._reverse(side, price)
                return
        elif is_long or is_short:
            return
        self._submit_entry_order(side, price)

    def _loss_exit_required(self, last: float) -> bool:
        """Source open-loss stop; a position without a strategy record fails closed."""
        ratio = self._open_profit_ratio(last)
        if ratio is None:
            return True
        return ratio <= -float(self.config.stop_loss_pct) / 100.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry_order(self, side: OrderSide, price: float) -> bool:
        """Size one opening order through the managed decision, then submit it."""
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

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only; the new side opens only once flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once flat with nothing pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or not self.portfolio.is_flat(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._submit_entry_order(side, price)

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
