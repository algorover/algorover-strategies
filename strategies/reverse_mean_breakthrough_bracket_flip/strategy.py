from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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

STRATEGY_SLUG = "reverse-mean-breakthrough-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _wilder_rsi(closes: deque[float], period: int) -> float | None:
    if len(closes) < period + 1:
        return None
    window = list(closes)[-(period + 1) :]
    gains = 0.0
    losses = 0.0
    for idx in range(1, len(window)):
        change = window[idx] - window[idx - 1]
        if change > 0.0:
            gains += change
        else:
            losses -= change
    avg_gain = gains / period
    avg_loss = losses / period
    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0.0 else 0.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def _cci_value(src: float, window: tuple[float, ...]) -> float | None:
    if len(window) < 2:
        return None
    mean = sum(window) / len(window)
    dev = sum(abs(v - mean) for v in window) / len(window)
    if dev == 0.0:
        return 0.0
    return (src - mean) / (0.015 * dev)


class ReverseMeanBreakthroughBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 0.001
    entry_signal_source: str = "CCI"
    cci_momentum_length: PositiveInt = 10
    use_divergence: bool = False
    rsi_overbought: PositiveFloat = 65.0
    rsi_oversold: PositiveFloat = 35.0
    rsi_length: PositiveInt = 14
    ema_period: PositiveInt = 200
    band_multiplier: PositiveFloat = 1.6
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class ReverseMeanBreakthroughBracketFlip(Strategy):
    """CCI/RSI mean-reversion band breakthrough with percent stop and band exit.

    FMZ index 5532 (逆转均值突破策略Reverse-Mean-Breakthrough-Strategy.md).
    Pine reversal entries on CCI zero cross with recent RSI extremes and EMA band
    position;     ``strategy.exit`` stop uses literal pips — replaced by ``stop_loss_pct``
    (0.1% default). ``strategy.close_all`` when price breaches outer bands. Source
    ``period: 3m`` → ``3-MINUTE-LAST-EXTERNAL``.

    Changelog 2026-08-21: review 5532 — entry before band ``close_all`` and stop
    check matches Pine if-block order.

    Changelog 2026-09-26: Strategy Refactor V3. Openings are sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (legacy
    ``notional_fraction`` 0.3 = ``leverage`` x ``order_fraction``). The fractional
    ``stop_loss_pct`` is now measured from the actual average fill read from the cached
    position (restart-safe) and is checked on every completed bar, including bars
    without a ready signal; a breach cancels open orders and closes reduce-only
    through a persistent latch until flat with nothing pending. Flips close first and
    open only after ``on_position_closed`` proves the account flat; a band breach on
    the same bar drops the deferred entry, as the source would close it.
    """

    def __init__(self, config: ReverseMeanBreakthroughBracketFlipConfig) -> None:
        super().__init__(config)
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct (fraction) must be in [0.0001, 1)")
        ema_len = int(config.ema_period)
        cci_len = int(config.cci_momentum_length)
        rsi_len = int(config.rsi_length)
        history = max(ema_len + 5, cci_len + 5, rsi_len + 5)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=history)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._rsi_hist: deque[float] = deque(maxlen=4)
        self._ema = ExponentialMovingAverage(ema_len)
        self._prev_cci: float | None = None
        self._prev_mom: float | None = None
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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        signals = self._update_signals(bar)
        if trade:
            self._trade(
                signals, bar.high.as_double(), bar.low.as_double(), bar.close.as_double(),
            )
        return self._ema.initialized

    def _update_signals(self, bar: Bar) -> dict[str, float | bool | None] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._ema.update_raw(close)

        cci_len = int(self.config.cci_momentum_length)
        rsi_len = int(self.config.rsi_length)
        ema_len = int(self.config.ema_period)

        if len(self._closes) < max(cci_len, rsi_len + 1, ema_len):
            return None

        rsi = _wilder_rsi(self._closes, rsi_len)
        if rsi is None:
            return None
        self._rsi_hist.append(rsi)
        rsi_vals = list(self._rsi_hist)
        oversold_ago = any(v <= float(self.config.rsi_oversold) for v in rsi_vals[-4:])
        overbought_ago = any(v >= float(self.config.rsi_overbought) for v in rsi_vals[-4:])

        cci_window = tuple(list(self._closes)[-cci_len:])
        cci = _cci_value(close, cci_window)
        if cci is None:
            return None

        mom_len = cci_len if self.config.entry_signal_source == "Momentum" else 10
        mom = None
        if len(self._closes) > mom_len:
            mom = close - list(self._closes)[-(mom_len + 1)]

        cci_cross_up = False
        cci_cross_down = False
        if self.config.entry_signal_source == "Momentum" and mom is not None and self._prev_mom is not None:
            cci_cross_up = _crossed_over(self._prev_mom, 0.0, mom, 0.0)
            cci_cross_down = _crossed_under(self._prev_mom, 0.0, mom, 0.0)
        elif self._prev_cci is not None:
            cci_cross_up = _crossed_over(self._prev_cci, 0.0, cci, 0.0)
            cci_cross_down = _crossed_under(self._prev_cci, 0.0, cci, 0.0)

        self._prev_cci = cci
        if mom is not None:
            self._prev_mom = mom

        mean = float(self._ema.value) if self._ema.initialized else None
        upper = lower = None
        if mean is not None and len(self._closes) >= ema_len:
            window = list(self._closes)[-ema_len:]
            avg = sum(window) / len(window)
            variance = sum((v - avg) ** 2 for v in window) / len(window)
            std_dev = variance**0.5
            mult = float(self.config.band_multiplier)
            upper = mean + std_dev * mult
            lower = mean - std_dev * mult

        bullish_div = len(rsi_vals) >= 3 and rsi_vals[-1] > rsi_vals[-2] and rsi_vals[-2] < rsi_vals[-3]
        bearish_div = len(rsi_vals) >= 3 and rsi_vals[-1] < rsi_vals[-2] and rsi_vals[-2] > rsi_vals[-3]
        div_ok_short = not self.config.use_divergence or bullish_div
        div_ok_long = not self.config.use_divergence or bearish_div

        short_entry = (
            cci_cross_up
            and oversold_ago
            and div_ok_short
            and mean is not None
            and high >= mean
            and low >= mean
        )
        long_entry = (
            cci_cross_down
            and overbought_ago
            and div_ok_long
            and mean is not None
            and high <= mean
            and low <= mean
        )

        return {"long_entry": long_entry, "short_entry": short_entry,
                "upper": upper, "lower": lower}

    def _trade(
        self,
        signals: dict[str, float | bool | None] | None,
        high: float,
        low: float,
        close: float,
    ) -> None:
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if signals is not None:
            if signals["long_entry"] and not is_long:
                self._stage(OrderSide.BUY, close, opposite_open=is_short)
            elif signals["short_entry"] and not is_short:
                self._stage(OrderSide.SELL, close, opposite_open=is_long)

            upper = signals["upper"]
            lower = signals["lower"]
            if upper is not None and lower is not None and (high >= upper or low <= lower):
                # Source close_all: also drops a flip entry still waiting for the close.
                self._deferred_entry = None
                if self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id):
                    self.close_all_positions(trade_id, reduce_only=True)
                return

        # Source stop check runs after the entry block on the same bar; the level comes
        # from the actual average fill of the cached position.
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (is_long or is_short) and self._stop_hit(high, low, is_long=is_long):
            self._latch_exit(True)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

        Returns True while the exit is still in progress; no entry happens on this path.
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
        """Fractional loss exit from the actual average fill; restart-safe (cache)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct) * 100.0
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._rsi_hist.clear()
        self._ema.reset()
        self._prev_cci = None
        self._prev_mom = None
        self._exit_pending = False
        self._deferred_entry = None
