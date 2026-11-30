from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Stochastic:
    def __init__(self, length: int, smooth_k: int, smooth_d: int) -> None:
        self._length = length
        self._smooth_k = smooth_k
        self._smooth_d = smooth_d
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._closes: deque[float] = deque(maxlen=length)
        self._raw_k: deque[float] = deque(maxlen=smooth_k)
        self._k_vals: deque[float] = deque(maxlen=smooth_d)
        self.k = 0.0
        self.d = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._closes) < self._length:
            return
        highest = max(self._highs)
        lowest = min(self._lows)
        raw = 100.0 * (close - lowest) / (highest - lowest) if highest != lowest else 50.0
        self._raw_k.append(raw)
        if len(self._raw_k) < self._smooth_k:
            return
        self.k = sum(self._raw_k) / self._smooth_k
        self._k_vals.append(self.k)
        if len(self._k_vals) < self._smooth_d:
            return
        self.d = sum(self._k_vals) / self._smooth_d
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_k.clear()
        self._k_vals.clear()
        self.k = self.d = 0.0
        self._initialized = False


STRATEGY_SLUG = "mtf-stoch-sma-cross-trend-flip"


class MtfStochSmaCrossTrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    med_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    long_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    ma_trend_length: PositiveInt = 50
    stoch_length: PositiveInt = 18
    stoch_overbought: PositiveFloat = 80.0
    stoch_oversold: PositiveFloat = 20.0
    stoch_smooth_k: PositiveInt = 14
    stoch_smooth_d: PositiveInt = 14
    ma_fast_length: PositiveInt = 7
    ma_slow_length: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfStochSmaCrossTrendFlip(Strategy):
    """Long/short when long-term SMA trend, medium Stoch, and entry MA cross align.

    FMZ index 4088 (Multiple-Timeframe-Trend-Strategy.md). Executable Pine ``period: 1m`` with
    ``entry_position=5`` (5m), ``med_term=20`` (→ ``15-MINUTE``, Binance no 20m),
    ``long_term=80`` (→ ``1-HOUR``, Binance no 80m). ``long_term_trend`` is ``sma > close``
    (``false`` = bull). Exit on medium-term Stoch K/D cross. Signal bar ``5-MINUTE``.
    Review 2026-08-18: dedupe bar subscriptions; simplify med-term Stoch prev K/D tracking.

    Managed runtime contract (Strategy Refactor V3): opening orders go only through the
    shared capital-fraction decision with the Runtime exposure snapshot. A reversal closes
    the opposite position reduce-only first and opens only once flat with nothing pending.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed 5-minute entry bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with nothing pending;
    no entry on that path. A position without a strategy position record (for example
    after a restart) is closed.
    """

    def __init__(self, config: MtfStochSmaCrossTrendFlipConfig) -> None:
        super().__init__(config)
        if config.ma_fast_length >= config.ma_slow_length:
            raise ValueError("ma_fast_length must be less than ma_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self.entry_bar_type = _derive_bar_type(config.instrument_id, config.entry_bar_spec)
        self.med_bar_type = _derive_bar_type(config.instrument_id, config.med_bar_spec)
        self.long_bar_type = _derive_bar_type(config.instrument_id, config.long_bar_spec)
        self._long_sma = SimpleMovingAverage(int(config.ma_trend_length))
        self._long_close = 0.0
        self._long_bear_trend = False
        self._stoch = _Stochastic(
            int(config.stoch_length),
            int(config.stoch_smooth_k),
            int(config.stoch_smooth_d),
        )
        self._prev_k: float | None = None
        self._prev_d: float | None = None
        self._entry_fast = SimpleMovingAverage(int(config.ma_fast_length))
        self._entry_slow = SimpleMovingAverage(int(config.ma_slow_length))
        self._prev_entry_fast: float | None = None
        self._prev_entry_slow: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in {self.entry_bar_type, self.med_bar_type, self.long_bar_type}:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.long_bar_type:
            self._advance_long(data)
        elif data.bar_type == self.med_bar_type:
            self._advance_med(data)
        elif data.bar_type == self.entry_bar_type:
            self._advance_entry(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.long_bar_type:
            self._advance_long(bar)
            return
        if bar.bar_type == self.med_bar_type:
            self._advance_med(bar)
            return
        if bar.bar_type != self.entry_bar_type:
            return

        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        bull_entry, bear_entry = self._advance_entry(bar, trade=True)
        bull_exit, bear_exit = self._exit_signals()
        if self._risk_exit(bar):
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if bull_exit and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if bear_exit and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False

        if self._has_pending():
            return

        if bull_entry and not is_long:
            self._reverse_to(OrderSide.BUY, bar.close.as_double())
        elif bear_entry and not is_short:
            self._reverse_to(OrderSide.SELL, bar.close.as_double())

    def _advance_long(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._long_sma.update_raw(close)
        self._long_close = close
        if self._long_sma.initialized:
            self._long_bear_trend = float(self._long_sma.value) > close

    def _advance_med(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_k, prev_d = self._stoch.k, self._stoch.d
        self._stoch.update(high, low, close)
        if self._stoch.initialized:
            self._prev_k = prev_k
            self._prev_d = prev_d

    def _advance_entry(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_fast = self._prev_entry_fast
        prev_slow = self._prev_entry_slow
        self._entry_fast.update_raw(close)
        self._entry_slow.update_raw(close)
        bull_entry = bear_entry = False
        if (
            trade
            and self._entry_fast.initialized
            and self._entry_slow.initialized
            and self._stoch.initialized
            and prev_fast is not None
            and prev_slow is not None
        ):
            fast = float(self._entry_fast.value)
            slow = float(self._entry_slow.value)
            k = self._stoch.k
            d = self._stoch.d
            ob = float(self.config.stoch_overbought)
            os_ = float(self.config.stoch_oversold)
            overbought = k >= ob or d >= ob
            oversold = k <= os_ or d <= os_
            ma_cross_up = _crossed_over(prev_fast, prev_slow, fast, slow)
            ma_cross_dn = _crossed_under(prev_fast, prev_slow, fast, slow)
            bull_entry = (
                not self._long_bear_trend
                and not overbought
                and not oversold
                and k > d
                and ma_cross_up
            )
            bear_entry = (
                self._long_bear_trend
                and not overbought
                and not oversold
                and k < d
                and ma_cross_dn
            )
        if self._entry_fast.initialized:
            self._prev_entry_fast = float(self._entry_fast.value)
        if self._entry_slow.initialized:
            self._prev_entry_slow = float(self._entry_slow.value)
        return bull_entry, bear_entry

    def _exit_signals(self) -> tuple[bool, bool]:
        if self._prev_k is None or self._prev_d is None or not self._stoch.initialized:
            return False, False
        k = self._stoch.k
        d = self._stoch.d
        bull_exit = _crossed_under(self._prev_k, self._prev_d, k, d)
        bear_exit = _crossed_over(self._prev_k, self._prev_d, k, d)
        return bull_exit, bear_exit

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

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
        for bar_type in {self.entry_bar_type, self.med_bar_type, self.long_bar_type}:
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._long_sma.reset()
        self._stoch.reset()
        self._entry_fast.reset()
        self._entry_slow.reset()
        self._long_close = 0.0
        self._long_bear_trend = False
        self._prev_k = None
        self._prev_d = None
        self._prev_entry_fast = None
        self._prev_entry_slow = None
