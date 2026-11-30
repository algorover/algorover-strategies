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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "meaningful-bar-breakout-flip"

class MeaningfulBarBreakoutFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    body_avg_period: PositiveInt = 6
    meaningful_bar_divisor: PositiveFloat = 3.0
    body_size_multiplier: PositiveFloat = 3.0
    min_body_fraction: PositiveFloat = 5.0
    exit_body_fraction: PositiveFloat = 2.0
    meaningful_streak: PositiveInt = 3
    sma_filter_period: PositiveInt = 10
    use_sma_filter: bool = False
    allow_long: bool = True
    allow_short: bool = True
    use_martingale: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MeaningfulBarBreakoutFlip(Strategy):
    """Meaningful-bar streak and body breakout flips.

    FMZ index 3408 (AlexIncs-Bar-v12-Breakout-Accumulation-Strategy-Based-on-Meaningful-Bar-Filtering.md).
    Counts meaningful bars (body > avg/3); long/short on streak>=3 or large body breakout;
    exits on aligned bar with body > avg/2. SMA filter optional (default off). Source
    ``period: 30m`` → ``30-MINUTE-LAST-EXTERNAL``. Managed ``order_fraction`` 0.3 replaces
    the legacy equity-percent ``notional_fraction``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders; a same-bar exit signal cancels that deferred entry. The source martingale
    doubles without limit after each losing exit, which cannot be bounded by the exposure
    envelope, so ``use_martingale`` stays off (the preset value) and construction rejects it.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch; unbounded martingale rejected.
    """

    def __init__(self, config: MeaningfulBarBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.use_martingale:
            raise ValueError(
                "use_martingale is unsupported: the source multiplier doubles without a bound",
            )
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._body_window: deque[float] = deque(maxlen=int(config.body_avg_period))
        self._body_history: deque[float] = deque(maxlen=3)
        self._meanful_bullish: int = 0
        self._meanful_bearish: int = 0
        self._first_bullish_open: float | None = None
        self._first_bearish_open: float | None = None
        self._sma_sum: float = 0.0
        self._close_window: deque[float] = deque(maxlen=int(config.sma_filter_period))
        self._prev_bar_dir: int = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._prev_max3: float = 0.0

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
        sig = self._advance(bar)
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
            if sig is not None:
                sig["exit"] = False
        if sig is None or self._has_pending():
            return

        close = bar.close.as_double()
        up = sig["up1"] or sig["up2"]
        dn = sig["dn1"] or sig["dn2"]

        side: OrderSide | None = None
        if up and self.config.allow_long:
            if not is_long:
                side = OrderSide.BUY
        elif dn and self.config.allow_short:
            if not is_short:
                side = OrderSide.SELL

        if sig["exit"] and in_position:
            # The source exit runs after entries and flattens a same-bar flip.
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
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

    def _advance(self, bar: Bar) -> dict[str, bool] | None:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        body = abs(close - open_)
        bar_dir = 1 if close > open_ else (-1 if close < open_ else 0)

        if bar_dir == 1 and self._prev_bar_dir != 1:
            self._first_bullish_open = open_
        if bar_dir == -1 and self._prev_bar_dir != -1:
            self._first_bearish_open = open_
        self._prev_bar_dir = bar_dir

        self._body_window.append(body)
        if len(self._body_window) < int(self.config.body_avg_period):
            return None
        abody = sum(self._body_window) / len(self._body_window)

        self._close_window.append(close)
        smafilter = (
            sum(self._close_window) / len(self._close_window)
            if len(self._close_window) == int(self.config.sma_filter_period)
            else close
        )

        prev_max3 = self._prev_max3
        self._body_history.append(body)
        if len(self._body_history) >= 3:
            b0, b1, b2 = (
                self._body_history[-1],
                self._body_history[-2],
                self._body_history[-3],
            )
            self._prev_max3 = max(b0, b1, b2)
        else:
            self._prev_max3 = body

        meanfulbar = body > abody / float(self.config.meaningful_bar_divisor)
        if meanfulbar:
            if bar_dir == 1:
                self._meanful_bullish += 1
                self._meanful_bearish = 0
            elif bar_dir == -1:
                self._meanful_bearish += 1
                self._meanful_bullish = 0

        min_body = body > abody / float(self.config.min_body_fraction)
        sma_long_ok = not self.config.use_sma_filter or close < smafilter
        sma_short_ok = not self.config.use_sma_filter or close > smafilter

        is_long, is_short = self._position_flags()
        avg_entry = self._avg_entry()
        flat_or_underwater_long = avg_entry is None or close < avg_entry
        flat_or_underwater_short = avg_entry is None or close > avg_entry

        up1 = (
            self._meanful_bearish >= int(self.config.meaningful_streak)
            and flat_or_underwater_long
            and min_body
            and sma_long_ok
        )
        up2 = (
            bar_dir == -1
            and body > prev_max3 * float(self.config.body_size_multiplier)
            and flat_or_underwater_long
            and min_body
            and sma_long_ok
        )
        dn1 = (
            self._meanful_bullish >= int(self.config.meaningful_streak)
            and flat_or_underwater_short
            and min_body
            and sma_short_ok
        )
        dn2 = (
            bar_dir == 1
            and body > prev_max3 * float(self.config.body_size_multiplier)
            and flat_or_underwater_short
            and min_body
            and sma_short_ok
        )
        exit_sig = (
            ((is_long and bar_dir == 1) or (is_short and bar_dir == -1))
            and body > abody / float(self.config.exit_body_fraction)
            and (is_long or is_short)
        )

        return {"up1": up1, "up2": up2, "dn1": dn1, "dn2": dn2, "exit": exit_sig}

    def _position_flags(self) -> tuple[bool, bool]:
        portfolio = self.portfolio
        if portfolio is None:
            return False, False
        return (
            portfolio.is_net_long(self.config.instrument_id),
            portfolio.is_net_short(self.config.instrument_id),
        )

    def _avg_entry(self) -> float | None:
        cache = self.cache
        if cache is None:
            return None
        positions = cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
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
        self._body_window.clear()
        self._body_history.clear()
        self._close_window.clear()
        self._prev_max3 = 0.0
        self._meanful_bullish = 0
        self._meanful_bearish = 0
        self._first_bullish_open = None
        self._first_bearish_open = None
        self._prev_bar_dir = 0
        self._exit_pending = False
        self._deferred_entry = None
