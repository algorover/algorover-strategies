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
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-cycle-atr-breakout"


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 1.0 / period
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class EmaCycleAtrBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short: PositiveInt = 5
    ema_middle: PositiveInt = 20
    ema_long: PositiveInt = 40
    atr_key: PositiveFloat = 2.0
    atr_period: PositiveInt = 7
    atr_rsi_length: PositiveInt = 25
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class EmaCycleAtrBreakout(Strategy):
    """EMA cycle stack filter with ATR trailing-stop breakout entries.

    FMZ index 3225 (Momentum-Breakout-Strategy-Based-on-Cycle-Judgment-with-Moving-Averages.md).
    Pine classifies EMA 5/20/40 ordering into bull/bear cycles, then enters long on
  ``buy`` (price above ATR trail plus EMA(1) cross up) when ``rsi(atr,25)>50`` and
    bull cycle; short symmetric. Opposite signal closes then opens flip side. Source
    backtest ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL``. Limit entries are
    approximated as market orders on the signal bar.

    Managed runtime contract: one netting position. Openings are sized by the shared
    capital-fraction decision (``initial_capital x leverage x order_fraction``, replacing
    the source fixed quantity) against the Runtime exposure snapshot. A flip closes the
    old side reduce-only first and opens the new side only once flat with no working
    orders. Migration-added loss exit (not in the source): ``stop_loss_pct`` from the
    actual average fill, checked on completed bar lows (long) / highs (short) and
    derived from the cached position on every bar, so a restarted position is protected
    without stored state. The stop cancels open orders and latches reduce-only closes
    until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flips,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaCycleAtrBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.ema_short))
        self._ema_middle = ExponentialMovingAverage(int(config.ema_middle))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long))
        self._atr_rsi_seed: float | None = None
        self._atr_rsi_values: deque[float] = deque(maxlen=int(config.atr_rsi_length) + 2)
        self._prev_close: float | None = None
        self._prev_trail: float | None = None
        self._prev_src: float | None = None
        self._trail_stop = 0.0
        self._tr_sum = 0.0
        self._tr_count = 0
        self._atr_rma: float | None = None
        self._atr14_rma: float | None = None
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None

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
        prior_trail = self._prev_trail
        prior_src = self._prev_src
        state = self._advance(bar)
        # A flip that could not open before the next bar is stale; the new bar decides.
        self._pending_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(bar)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None or prior_trail is None or prior_src is None or self._has_pending():
            return

        long_sig, short_sig = self._entry_signals(state, prior_trail, prior_src)
        src = state[0]
        if long_sig:
            if is_short:
                self._reverse(OrderSide.BUY, src)
            elif not is_long:
                self._enter(OrderSide.BUY, src)
        elif short_sig:
            if is_long:
                self._reverse(OrderSide.SELL, src)
            elif not is_short:
                self._enter(OrderSide.SELL, src)

    @staticmethod
    def _entry_signals(
        state: tuple[float, float, bool, bool, bool],
        prior_trail: float,
        prior_src: float,
    ) -> tuple[bool, bool]:
        """Return ``(long_signal, short_signal)`` for one completed bar."""
        src, trail, bull, bear, atr_valid = state
        prev_trail = prior_trail if prior_trail > 0.0 else trail
        above = crossed_over(prior_src, prev_trail, src, trail)
        below = crossed_over(prev_trail, prior_src, trail, src)
        buy = src > trail and above
        sell = src < trail and below
        return buy and bull and atr_valid, sell and bear and atr_valid

    def _true_range(self, high: float, low: float, close: float) -> float:
        if self._prev_close is None:
            return high - low
        return max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))

    def _advance(self, bar: Bar) -> tuple[float, float, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        src = close

        tr = self._true_range(high, low, close)
        period = int(self.config.atr_period)
        self._atr_rma = rma_next(self._atr_rma, tr, period)
        self._atr14_rma = rma_next(self._atr14_rma, tr, 14)

        if self._atr_rma is None or self._atr14_rma is None:
            self._prev_close = close
            self._prev_src = src
            self._prev_trail = self._trail_stop
            return None

        n_loss = float(self.config.atr_key) * self._atr_rma
        prev_trail = self._trail_stop
        prev_src = self._prev_src if self._prev_src is not None else src

        if src > prev_trail > 0.0 and prev_src > prev_trail:
            trail = max(prev_trail, src - n_loss)
        elif src < prev_trail and prev_src < prev_trail:
            trail = min(prev_trail, src + n_loss)
        elif src > prev_trail:
            trail = src - n_loss
        else:
            trail = src + n_loss
        self._trail_stop = trail

        self._ema_short.update_raw(close)
        self._ema_middle.update_raw(close)
        self._ema_long.update_raw(close)
        if not (
            self._ema_short.initialized
            and self._ema_middle.initialized
            and self._ema_long.initialized
        ):
            self._prev_close = close
            self._prev_src = src
            self._prev_trail = trail
            return None

        es = float(self._ema_short.value)
        em = float(self._ema_middle.value)
        el = float(self._ema_long.value)
        cycle_1 = es > em > el
        cycle_2 = em > es > el
        cycle_3 = em > el > es
        cycle_4 = el > em > es
        cycle_5 = el > es > em
        cycle_6 = es > el > em
        bull = cycle_1 or cycle_2 or cycle_3
        bear = cycle_4 or cycle_5 or cycle_6

        self._atr_rsi_values.append(self._atr14_rma)
        atr_rsi = self._wilder_rsi_on_atr()
        atr_valid = atr_rsi is not None and atr_rsi > 50.0

        self._prev_close = close
        self._prev_src = src
        self._prev_trail = trail
        if atr_rsi is None:
            return None
        return (src, trail, bull, bear, atr_valid)

    def _wilder_rsi_on_atr(self) -> float | None:
        period = int(self.config.atr_rsi_length)
        if len(self._atr_rsi_values) < period + 1:
            return None
        window = list(self._atr_rsi_values)[-(period + 1) :]
        gains = 0.0
        losses = 0.0
        for idx in range(1, len(window)):
            delta = window[idx] - window[idx - 1]
            if delta >= 0.0:
                gains += delta
            else:
                losses -= delta
        avg_gain = gains / period
        avg_loss = losses / period
        if avg_loss == 0.0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    # ------------------------------------------------------------ risk exits

    def on_position_closed(self, event) -> None:
        if self._exit_pending:
            if not self._open_positions() and not self._has_pending():
                self._exit_pending = False
            return
        self._try_pending_entry()

    def _stop_hit(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        if not positions:
            # Net position without a strategy position record: exit rather than hold it.
            return True
        pct = float(self.config.stop_loss_pct)
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                return True
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only; open only once flat with nothing pending."""
        self._pending_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_entry = None
        self._enter(*pending)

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
        """Size the opening order from the Runtime snapshot (never assumes flat/zero)."""
        assert self.instrument is not None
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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_short.reset()
        self._ema_middle.reset()
        self._ema_long.reset()
        self._atr_rsi_values.clear()
        self._prev_close = None
        self._prev_src = None
        self._prev_trail = None
        self._trail_stop = 0.0
        self._atr_rma = None
        self._atr14_rma = None
        self._exit_pending = False
        self._pending_entry = None
