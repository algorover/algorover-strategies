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
from nautilus_trader.config import NonNegativeFloat, PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "zl-trend-score-vol-bracket-flip"


class ZlTrendScoreVolBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 50
    volatility_multiplier: PositiveFloat = 1.5
    loop_start: PositiveInt = 1
    loop_end: PositiveInt = 50
    threshold_up: int = 5
    threshold_down: int = -5
    take_profit_pct: PositiveFloat = 8.0
    stop_pct: NonNegativeFloat = 0.0
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 200


class ZlTrendScoreVolBracketFlip(Strategy):
    """Zero-lag basis trend score with ATR volatility band and percent brackets.

    FMZ index 5641 (零延迟趋势动量指标交易策略-Zero-Lag-Trend-Momentum-Indicator-Trading-Strategy.md).
    Pine ``zl_basis = ema(2*close - close[lag], length)`` with lag ``floor((length-1)/2)``,
    ``score`` counts higher/lower comparisons over ``loop_start..loop_end``, and entries fire
    when score crosses thresholds and close clears ``zl_basis ± highest(atr,length*3)*mult``.
    ``strategy.exit`` uses ``signalpct=8`` take-profit and ``stoppct=0`` stop at bar close.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``; unused ``timeframe: 10`` input ignored.
    Review 2026-08-21: short bracket hit uses Pine stop/limit variable swap.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (replaces
    percent-of-equity sizing). The Pine close-anchored brackets are re-anchored
    every bar, so they are kept as source exits; a same-bar entry after such a
    close, or a reversal, opens only once flat with no working orders. A
    ``stop_loss_pct`` loss exit (not in the source) from the actual average fill is
    checked on completed bars; it cancels orders and latches reduce-only closes
    until actually flat.
    """

    def __init__(self, config: ZlTrendScoreVolBracketFlipConfig) -> None:
        super().__init__(config)
        if config.loop_start > config.loop_end:
            raise ValueError("loop_start must be <= loop_end")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_entry: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.length)
        self._lag = (length - 1) // 2
        self._zl_ema = ExponentialMovingAverage(length)
        self._closes: deque[float] = deque(maxlen=length * 3 + self._lag + 2)
        self._basis_history: deque[float] = deque(maxlen=int(config.loop_end) + 2)
        self._true_ranges: list[float] = []
        self._atr: float | None = None
        self._atr_history: deque[float] = deque(maxlen=length * 3)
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

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        # A staged entry that could not open before the next bar is stale.
        self._pending_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or self._pct_stop_due(is_long, is_short, high, low):
            self._advance(bar, trade=True)
            self._clear_brackets()
            self._run_exit_latch(is_long, is_short)
            return

        position_open = is_long or is_short
        close_sent = False
        if is_long or is_short:
            self._refresh_brackets(close)
            if is_long and self._long_bracket_hit(high, low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                close_sent = True
                is_long = False
            elif is_short and self._short_bracket_hit(high, low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                close_sent = True
                is_short = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        long_sig, short_sig = signals
        if long_sig and not is_long:
            self._open_or_stage(
                OrderSide.BUY, close, position_open=position_open, close_sent=close_sent,
            )
        elif short_sig and not is_short:
            self._open_or_stage(
                OrderSide.SELL, close, position_open=position_open, close_sent=close_sent,
            )

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._refresh_brackets(price)

    def _pct_stop_due(self, is_long: bool, is_short: bool, high: float, low: float) -> bool:
        """Added loss exit: completed bar beyond stop_loss_pct from the actual average fill.

        A position without a usable average fill (e.g. after a restart) fails closed.
        """
        if not (is_long or is_short):
            return False
        average = self._average_entry()
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)

        prev_close = self._closes[-2] if len(self._closes) >= 2 else close
        true_range = max(high - low, abs(high - prev_close), abs(low - prev_close))
        self._update_atr(true_range)

        if len(self._closes) <= self._lag:
            return None
        lagged = self._closes[-1 - self._lag]
        zl_input = 2.0 * close - lagged
        self._zl_ema.update_raw(zl_input)
        if not self._zl_ema.initialized or self._atr is None:
            return None

        basis = float(self._zl_ema.value)
        self._basis_history.append(basis)
        self._atr_history.append(self._atr)
        atr_window = int(self.config.length) * 3
        if len(self._atr_history) < atr_window:
            return None

        volatility = max(self._atr_history) * float(self.config.volatility_multiplier)
        score = self._trend_score()
        if score is None:
            return None

        long_sig = score > int(self.config.threshold_up) and close > basis + volatility
        short_sig = score < int(self.config.threshold_down) and close < basis - volatility
        if not trade:
            return None
        return long_sig, short_sig

    def _trend_score(self) -> int | None:
        if len(self._basis_history) <= int(self.config.loop_end):
            return None
        values = list(self._basis_history)
        total = 0
        for offset in range(int(self.config.loop_start), int(self.config.loop_end) + 1):
            if values[-1] > values[-1 - offset]:
                total += 1
            elif values[-1] < values[-1 - offset]:
                total -= 1
        return total

    def _update_atr(self, true_range: float) -> None:
        period = int(self.config.length)
        if self._atr is not None:
            self._atr = (self._atr * (period - 1) + true_range) / period
            return
        self._true_ranges.append(true_range)
        if len(self._true_ranges) == period:
            self._atr = sum(self._true_ranges) / period

    def _refresh_brackets(self, close: float) -> None:
        stop_ratio = float(self.config.stop_pct) / 100.0
        tp_ratio = float(self.config.take_profit_pct) / 100.0
        self._stop_price = close * (1.0 - stop_ratio)
        self._take_profit_price = close * (1.0 + tp_ratio)

    def _long_bracket_hit(self, high: float, low: float) -> bool:
        if self._take_profit_price > 0.0 and high >= self._take_profit_price:
            return True
        return self._stop_price > 0.0 and low <= self._stop_price

    def _short_bracket_hit(self, high: float, low: float) -> bool:
        # Pine strategy.exit short uses stop=take_profit, limit=stop_loss variables.
        if self._take_profit_price > 0.0 and high >= self._take_profit_price:
            return True
        return self._stop_price > 0.0 and low <= self._stop_price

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

    def _average_entry(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_entry = None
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
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    # --------------------------------------------------------------- openings

    def _open_or_stage(
        self, side: OrderSide, price: float, *, position_open: bool, close_sent: bool,
    ) -> None:
        """Open from flat, or close reduce-only first and open only once flat."""
        if not position_open:
            self._open(side, price)
            return
        self._pending_entry = (side, price)
        if not close_sent:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        # The close may already have filled synchronously (backtest), before staging.
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_entry = None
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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._zl_ema.reset()
        self._closes.clear()
        self._basis_history.clear()
        self._true_ranges.clear()
        self._atr = None
        self._atr_history.clear()
        self._clear_brackets()
        self._pending_entry = None
        self._exit_pending = False
