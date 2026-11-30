from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "made-envelope-atr-trail-flip"


class MadeEnvelopeAtrTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 9
    percent_above: PositiveFloat = 0.5
    percent_below: PositiveFloat = 0.5
    displacement: PositiveInt = 13
    atr_period: PositiveInt = 15
    atr_multiplier: PositiveFloat = 2.0
    trade_reverse: bool = False
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.41


class MadeEnvelopeAtrTrailFlip(Strategy):
    """Displaced EMA envelope stance with ATR trailing-stop gate.

    FMZ index 3534 (Quantitative-Trading-Based-on-Moving-Average-Envelope-and-ATR-Trailing-Stop.md).
    Pine sticky ``pos`` from displaced EMA envelope bands; ``possig`` may reverse;
    entries require ``close`` above/below ``xATRTrailingStop``. The ``useATR`` input is
    plot-only (never referenced). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-14: pending gate only blocks new entries; ``close_all`` / flip
    closes run first (Pine exits must not wait on inflight entry orders).

    Managed runtime contract: opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot. A reversal closes
    the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders.
    ``stop_loss_pct`` closes reduce-only when a completed bar breaches the percentage
    from the actual average entry price (``avg_px_open``), then latches (cancel open
    orders, keep closing) until flat with nothing pending. A net position without a
    strategy position record (restart) is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, avg_px_open stop and exit latch.
    """

    def __init__(self, config: MadeEnvelopeAtrTrailFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._ema_history: deque[float] = deque(maxlen=int(config.displacement) + 2)
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._trail: float | None = None
        self._prev_close: float | None = None
        self._pos = 0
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
            is_long = is_short = in_position = False
        if state is None:
            return

        possig, atr_long, atr_short = state
        close = bar.close.as_double()
        pending = self._has_pending()

        if possig == 0:
            if in_position:
                self.close_all_positions(trade_id, reduce_only=True)
            return

        if possig == 1:
            if self.config.allow_long and atr_long:
                if is_short:
                    # Close the opposite position first; open only once actually flat.
                    self._deferred_entry = (OrderSide.BUY, close)
                    self.close_all_positions(trade_id, reduce_only=True)
                elif not pending and not is_long:
                    self._enter(OrderSide.BUY, close)
            elif is_long or (atr_long and in_position):
                self.close_all_positions(trade_id, reduce_only=True)
            return

        if possig == -1:
            if self.config.allow_short and atr_short:
                if is_long:
                    self._deferred_entry = (OrderSide.SELL, close)
                    self.close_all_positions(trade_id, reduce_only=True)
                elif not pending and not is_short:
                    self._enter(OrderSide.SELL, close)
            elif is_short or (atr_short and in_position):
                self.close_all_positions(trade_id, reduce_only=True)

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
        """Percent stop from the actual average fill; a missing record fails closed."""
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[int, bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = close if self._prev_close is None else self._prev_close
        prev_pos = self._pos

        self._ema.update_raw(close)
        self._atr.update_raw(high, low, close)

        if not self._ema.initialized or not self._atr.initialized:
            if self._ema.initialized:
                self._ema_history.append(float(self._ema.value))
            self._prev_close = close
            return None

        ema_val = float(self._ema.value)
        self._ema_history.append(ema_val)
        disp = int(self.config.displacement)
        if len(self._ema_history) <= disp:
            self._prev_close = close
            return None

        displaced = self._ema_history[-disp - 1]
        top = displaced * (100.0 + float(self.config.percent_above)) / 100.0
        bottom = displaced * (100.0 - float(self.config.percent_below)) / 100.0

        if close > top:
            self._pos = 1
        elif close < bottom:
            self._pos = -1
        else:
            self._pos = prev_pos

        possig = self._pos
        if self.config.trade_reverse:
            if possig == -1:
                possig = 1
            elif possig == 1:
                possig = -1

        n_loss = float(self.config.atr_multiplier) * float(self._atr.value)
        prior_trail = 0.0 if self._trail is None else self._trail
        if close > prior_trail and prev_close > prior_trail:
            self._trail = max(prior_trail, close - n_loss)
        elif close < prior_trail and prev_close < prior_trail:
            self._trail = min(prior_trail, close + n_loss)
        elif close > prior_trail:
            self._trail = close - n_loss
        else:
            self._trail = close + n_loss

        atr_long = close > self._trail
        atr_short = close < self._trail
        self._prev_close = close

        if not trade:
            return None
        return possig, atr_long, atr_short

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
        self._ema.reset()
        self._ema_history.clear()
        self._atr.reset()
        self._trail = None
        self._prev_close = None
        self._pos = 0
        self._exit_pending = False
        self._deferred_entry = None
