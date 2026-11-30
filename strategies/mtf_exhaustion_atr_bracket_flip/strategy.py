from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "mtf-exhaustion-atr-bracket-flip"


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            return self.value
        self.value = ((self.length - 1) * self.value + tr) / self.length
        return self.value


class _ExhaustionTracker:
    level1 = 9
    level2 = 12
    level3 = 14

    def __init__(self) -> None:
        self.cycle = 0
        self.bullish_signals = 0
        self.bearish_signals = 0
        self._closes: deque[float] = deque(maxlen=5)

    @staticmethod
    def _reset(close: float, close4: float) -> tuple[int, int, int]:
        bullish = bearish = 0
        cycle = 0
        if close < close4:
            bullish = 1
            cycle = 1
        elif close > close4:
            bearish = 1
            cycle = 1
        return bullish, bearish, cycle

    def update(self, close: float) -> tuple[bool, bool, bool, bool, bool, bool]:
        self._closes.append(close)
        if len(self._closes) < 5:
            return (False,) * 6
        close4 = self._closes[0]
        close3 = self._closes[1]
        close2 = self._closes[2]

        if self.cycle < 9:
            if close < close4:
                self.bullish_signals += 1
                self.bearish_signals = 0
                self.cycle = self.bullish_signals
            elif close > close4:
                self.bearish_signals += 1
                self.bullish_signals = 0
                self.cycle = self.bearish_signals
            else:
                self.bullish_signals, self.bearish_signals, self.cycle = self._reset(close, close4)
        elif self.bullish_signals > 0:
            if self.bullish_signals < (self.level3 - 1):
                if close < close3:
                    self.bullish_signals += 1
                    self.bearish_signals = 0
                    self.cycle = self.bullish_signals
                else:
                    self.bullish_signals, self.bearish_signals, self.cycle = self._reset(close, close4)
            elif self.bullish_signals == (self.level3 - 1):
                if close < close2:
                    self.bullish_signals = self.level3
                    self.cycle = self.bullish_signals
                else:
                    self.bullish_signals, self.bearish_signals, self.cycle = self._reset(close, close4)
            else:
                self.bullish_signals, self.bearish_signals, self.cycle = self._reset(close, close4)
        elif self.bearish_signals > 0:
            if self.bearish_signals < (self.level3 - 1):
                if close > close3:
                    self.bearish_signals += 1
                    self.bullish_signals = 0
                    self.cycle = self.bearish_signals
                else:
                    self.bullish_signals, self.bearish_signals, self.cycle = self._reset(close, close4)
            elif self.bearish_signals == (self.level3 - 1):
                if close > close2:
                    self.bearish_signals = self.level3
                    self.cycle = self.bearish_signals
                else:
                    self.bullish_signals, self.bearish_signals, self.cycle = self._reset(close, close4)
            else:
                self.bullish_signals, self.bearish_signals, self.cycle = self._reset(close, close4)
        else:
            self.bullish_signals, self.bearish_signals, self.cycle = self._reset(close, close4)

        bullish_l1 = self.bullish_signals == self.level1
        bearish_l1 = self.bearish_signals == self.level1
        bullish_l2 = self.bullish_signals == self.level2
        bearish_l2 = self.bearish_signals == self.level2
        bullish_l3 = self.bullish_signals == self.level3
        bearish_l3 = self.bearish_signals == self.level3

        if bullish_l3 or bearish_l3:
            self.bullish_signals = 0
            self.bearish_signals = 0
            self.cycle = 0

        return bullish_l1, bearish_l1, bullish_l2, bearish_l2, bullish_l3, bearish_l3


class MtfExhaustionAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    stop_atr_multiplier: PositiveFloat = 1.5
    risk_reward_ratio: PositiveFloat = 2.0
    trailing_stop_atr_multiplier: PositiveFloat = 1.0
    max_drawdown_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfExhaustionAtrBracketFlip(Strategy):
    """Multi-level close-streak exhaustion entries with ATR brackets.

    FMZ index 3783 (Multi-Timeframe-Market-Exhaustion-Analysis-Strategy-with-Risk-Management-System.md).
    Tracks bullish/bearish exhaustion counts at levels 9/12/14 from ``close`` vs ``close[4]``;
    enters on any level signal; exits via ATR stop/take-profit and optional ATR trail.
    Halts new trades when equity drawdown exceeds ``max_drawdown_pct``. Pine equity-based
    sizing replaced by managed ``order_fraction``; trailing point distance mapped to ATR multiple.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

  Changelog:
    2026-08-17: refresh ATR stop/take each bar from current close before trail tighten (Pine).
    2026-09-26 (Strategy Refactor V3): openings use the shared capital-fraction decision
      with the Runtime exposure snapshot (replacing the balance notional_fraction). An
      opposite signal closes reduce-only first and opens only in ``on_position_closed`` once
      flat with nothing pending. The ATR bracket is re-anchored on every close, so it is not
      a loss bound; ``stop_loss_pct`` from ``avg_px_open`` is added (also after a restart).
      The drawdown halt reads Runtime portfolio equity instead of the account balance. Risk
      exits latch reduce-only closes until actually flat with nothing pending; a position
      without a strategy position record is closed.
    """

    def __init__(self, config: MtfExhaustionAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.stop_atr_multiplier < 0.1 or config.trailing_stop_atr_multiplier < 0.1:
            raise ValueError("ATR stop and trail multipliers must be at least 0.1")
        if not 0.1 <= config.max_drawdown_pct <= 100.0:
            raise ValueError("max_drawdown_pct must be between 0.1 and 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._tracker = _ExhaustionTracker()
        self._atr = _WilderAtr(int(config.atr_length))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._equity_high = 0.0
        self._trading_halted = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        if self._has_pending():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        if self._check_drawdown():
            self._trading_halted = True

        signals = self._advance(bar, trade=True)
        bracket_hit = False
        if in_position and signals is not None and not self._trading_halted:
            atr = signals[2]
            if atr > 0.0:
                stop_dist = atr * float(self.config.stop_atr_multiplier)
                rr = float(self.config.risk_reward_ratio)
                trail_mult = float(self.config.trailing_stop_atr_multiplier)
                if is_long:
                    self._stop_price = close - stop_dist
                    self._take_profit_price = close + stop_dist * rr
                    trail = close - atr * trail_mult
                    self._stop_price = max(self._stop_price, trail)
                else:
                    self._stop_price = close + stop_dist
                    self._take_profit_price = close - stop_dist * rr
                    trail = close + atr * trail_mult
                    self._stop_price = min(self._stop_price, trail)
            bracket_hit = self._bracket_hit(long=is_long, high=high, low=low)
        risk_hit = in_position and (
            self._trading_halted
            or bracket_hit
            or self._risk_exit_hit(high, low, is_long=is_long)
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if signals is None or self._trading_halted:
            return

        long_sig, short_sig, atr = signals
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close, atr)
            else:
                self._open(OrderSide.BUY, close, atr)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close, atr)
            else:
                self._open(OrderSide.SELL, close, atr)

    def _open(self, side: OrderSide, close: float, atr: float) -> None:
        stop_dist = atr * float(self.config.stop_atr_multiplier)
        rr = float(self.config.risk_reward_ratio)
        if side == OrderSide.BUY:
            self._stop_price = close - stop_dist
            self._take_profit_price = close + stop_dist * rr
        else:
            self._stop_price = close + stop_dist
            self._take_profit_price = close - stop_dist * rr
        if not self._enter(side, close):
            self._clear_brackets()

    def _flip(self, side: OrderSide, price: float, atr: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price, atr)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price, atr = self._deferred_entry
        self._deferred_entry = None
        if (self._exit_pending or self._trading_halted or not self._is_flat()
                or self._has_pending()):
            return
        self._open(side, price, atr)

    def _check_drawdown(self) -> bool:
        """Equity drawdown from the running peak, read from Runtime portfolio equity."""
        assert self.instrument is not None
        equity_map = self.portfolio.equity(venue=self.config.instrument_id.venue)
        value = equity_map.get(self.instrument.settlement_currency) if equity_map else None
        if value is None:
            return False
        equity = value.as_double()
        if self._equity_high <= 0.0 or equity > self._equity_high:
            self._equity_high = equity
        if self._equity_high <= 0.0:
            return False
        drawdown = 100.0 * (self._equity_high - equity) / self._equity_high
        return drawdown >= float(self.config.max_drawdown_pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        atr = self._atr.update(high, low, close)
        flags = self._tracker.update(close)
        if atr is None:
            return None
        if not trade:
            return False, False, atr
        long_sig = flags[0] or flags[2] or flags[4]
        short_sig = flags[1] or flags[3] or flags[5]
        return long_sig, short_sig, atr

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        self._clear_brackets()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._tracker = _ExhaustionTracker()
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._clear_brackets()
        self._equity_high = 0.0
        self._trading_halted = False
        self._exit_pending = False
        self._deferred_entry = None
