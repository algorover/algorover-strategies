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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-alt-ribbon-turn-partial-bracket-flip"
MAX_TAKE_PROFIT_LEGS = 2


def _rising(values: deque[float], length: int) -> bool:
    if len(values) < length:
        return False
    seq = list(values)[-length:]
    return all(seq[i] > seq[i - 1] for i in range(1, len(seq)))


def _falling(values: deque[float], length: int) -> bool:
    if len(values) < length:
        return False
    seq = list(values)[-length:]
    return all(seq[i] < seq[i - 1] for i in range(1, len(seq)))


class EmaAltRibbonTurnPartialBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 16
    medium_ma_length: PositiveInt = 21
    slow_ma_length: PositiveInt = 26
    alt_timeframe_mult: PositiveInt = 4
    direction_lookback: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 0.02
    take_profit_leg_pct: PositiveFloat = 0.25
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class EmaAltRibbonTurnPartialBracketFlip(Strategy):
    """Alt EMA ribbon color-turn entries with partial TP and percent stop.

    FMZ index 5456 (趋势追随型MA均线交叉交易策略Trend-Following-Moving-Average-Crossover-Trading-Strategy.md).
    Executable Pine (QQE Cross v6 alerts build): long on ``turned_aqua`` when alt
    medium EMA direction flips bearish→bullish; short on ``turned_blue``; partial
    take-profit (25%+25%) on primary ribbon color reversal with slow/fast-alt
    ordering; ``strategy.exit`` stop at 2% from average price. Primary EMA
    16/21/26; alt ribbon lengths multiplied by 4. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. QQE alert paths omitted; bar entries match
    ``strategy.entry("Long"/"short")`` block.
    Review 2026-08-21: removed erroneous 3/4/5/2 overrides from default.json.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    reversal closes reduce-only first and opens the new side only once the
    strategy is flat with no working orders. Each of the two partial
    take-profits closes ``take_profit_leg_pct`` of the actual current position
    reduce-only. The stop (``stop_loss_pct`` fraction) is measured from the
    actual average fill against completed-bar low/high; a hit cancels orders
    and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: EmaAltRibbonTurnPartialBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction in (0, 1)")
        if not 0.0 < config.take_profit_leg_pct <= 1.0:
            raise ValueError("take_profit_leg_pct must be a fraction in (0, 1]")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        mult = int(config.alt_timeframe_mult)
        self._fast = ExponentialMovingAverage(int(config.fast_ma_length))
        self._medium = ExponentialMovingAverage(int(config.medium_ma_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ma_length))
        self._fast_alt = ExponentialMovingAverage(int(config.fast_ma_length) * mult)
        self._medium_alt = ExponentialMovingAverage(int(config.medium_ma_length) * mult)
        self._slow_alt = ExponentialMovingAverage(int(config.slow_ma_length) * mult)
        lookback = int(config.direction_lookback)
        self._medium_hist: deque[float] = deque(maxlen=lookback + 1)
        self._medium_alt_hist: deque[float] = deque(maxlen=lookback + 1)
        self._prev_primary_dir = 0
        self._prev_alt_dir = 0
        self._long_tp_count = 0
        self._short_tp_count = 0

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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch(is_long, is_short)
            return
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()

        if is_long and signals["take_profit_long"] and not signals["turned_blue"]:
            if self._long_tp_count < MAX_TAKE_PROFIT_LEGS and self._reduce(OrderSide.SELL):
                self._long_tp_count += 1
        elif is_short and signals["take_profit_short"] and not signals["turned_aqua"]:
            if self._short_tp_count < MAX_TAKE_PROFIT_LEGS and self._reduce(OrderSide.BUY):
                self._short_tp_count += 1

        if signals["turned_aqua"] and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signals["turned_blue"] and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        for ema in (
            self._fast,
            self._medium,
            self._slow,
            self._fast_alt,
            self._medium_alt,
            self._slow_alt,
        ):
            ema.update_raw(close)
        if not all(
            ema.initialized
            for ema in (
                self._fast,
                self._medium,
                self._slow,
                self._fast_alt,
                self._medium_alt,
                self._slow_alt,
            )
        ):
            return None
        medium = float(self._medium.value)
        medium_alt = float(self._medium_alt.value)
        self._medium_hist.append(medium)
        self._medium_alt_hist.append(medium_alt)
        lookback = int(self.config.direction_lookback)

        def _direction(values: deque[float]) -> int:
            if _rising(values, lookback):
                return 1
            if _falling(values, lookback):
                return -1
            return 0

        primary_dir = _direction(self._medium_hist)
        alt_dir = _direction(self._medium_alt_hist)
        turned_aqua = self._prev_alt_dir == -1 and alt_dir != -1
        turned_blue = self._prev_alt_dir != -1 and alt_dir == -1
        slow = float(self._slow.value)
        fast_alt = float(self._fast_alt.value)
        slow_alt = float(self._slow_alt.value)
        take_profit_long = (
            slow > fast_alt
            and slow > slow_alt
            and self._prev_primary_dir != -1
            and primary_dir == -1
        )
        take_profit_short = (
            slow < fast_alt
            and slow < slow_alt
            and self._prev_primary_dir == -1
            and primary_dir != -1
        )
        self._prev_primary_dir = primary_dir
        self._prev_alt_dir = alt_dir
        if not trade:
            return None
        return {
            "turned_aqua": turned_aqua,
            "turned_blue": turned_blue,
            "take_profit_long": take_profit_long,
            "take_profit_short": take_profit_short,
        }

    # ------------------------------------------------------------------ events

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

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

    # ------------------------------------------------------------ risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Fractional stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct) * 100.0
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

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

    def _reduce(self, side: OrderSide) -> bool:
        """Close ``take_profit_leg_pct`` of the actual current position, reduce-only."""
        assert self.instrument is not None
        current = sum(abs(float(position.quantity)) for position in self._open_positions())
        if current <= 0.0:
            return False
        try:
            qty = self.instrument.make_qty(
                current * float(self.config.take_profit_leg_pct), round_down=True,
            )
        except ValueError:
            return False
        if qty.as_double() <= 0.0:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
                reduce_only=True,
            ),
        )
        return True

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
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
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            self._long_tp_count = 0
            self._short_tp_count = 0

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
        for ema in (
            self._fast,
            self._medium,
            self._slow,
            self._fast_alt,
            self._medium_alt,
            self._slow_alt,
        ):
            ema.reset()
        self._medium_hist.clear()
        self._medium_alt_hist.clear()
        self._prev_primary_dir = 0
        self._prev_alt_dir = 0
        self._long_tp_count = 0
        self._short_tp_count = 0
        self._pending_reversal = None
        self._exit_pending = False
