from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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

STRATEGY_SLUG = "gaussian-ema-stochrsi-dip-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._prev_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None or self._avg_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.length:
                return None
            self._avg_gain = sum(self._seed_gains) / self.length
            self._avg_loss = sum(self._seed_losses) / self.length
        else:
            weight = self.length - 1
            self._avg_gain = (self._avg_gain * weight + gain) / self.length
            self._avg_loss = (self._avg_loss * weight + loss) / self.length
        if self._avg_loss == 0.0:
            return 100.0
        if self._avg_gain == 0.0:
            return 0.0
        rs = self._avg_gain / self._avg_loss
        return 100.0 - 100.0 / (1.0 + rs)

    def reset(self) -> None:
        self._prev_close = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._avg_gain = None
        self._avg_loss = None


class GaussianEmaStochrsiDipLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    gc_length: PositiveInt = 60
    gc_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 42
    stoch_length: PositiveInt = 42
    smooth_k: PositiveInt = 9
    smooth_d: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class GaussianEmaStochrsiDipLong(Strategy):
    """EMA stdev channel dip buy with StochRSI K-over-D confirmation.

    FMZ index 3713 (Gaussian-Channel-and-Stochastic-RSI-Based-Market-Trend-Capture-Strategy.md).
    Executable Pine: long on ``crossunder(close, lowerChannel) and k > d``; close on
    ``crossover(close, upperChannel)``. Source ``period: 3h`` unsupported on Binance →
    ``1-HOUR-LAST-EXTERNAL`` (Binance no 3-HOUR); lengths scaled 3x for equivalent lookback.
    Review 2026-08-17: channel stdev uses SMA mean of close per Pine ``ta.stdev(close)``, not EMA.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar low breaches the percentage below the actual
    average entry price (read from the cache every bar, so it also covers a restart), then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: GaussianEmaStochrsiDipLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.gc_length) + 1)
        self._ema: float | None = None
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._rsi_hist: deque[float] = deque(maxlen=int(config.stoch_length))
        self._stoch_raw_hist: deque[float] = deque(maxlen=int(config.smooth_k) + 1)
        self._k_hist: deque[float] = deque(maxlen=int(config.smooth_d) + 1)
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._exit_pending = False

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
        pending = self._has_pending()
        signals = None if pending else self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit():
                return
            is_long = False
        if pending or signals is None:
            return
        close = bar.close.as_double()
        if signals["exit"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if signals["entry"] and not is_long:
            self._enter(close)

    def _channel(self) -> tuple[float, float, float] | None:
        length = int(self.config.gc_length)
        if len(self._closes) < length or self._ema is None:
            return None
        window = list(self._closes)[-length:]
        sma = sum(window) / length
        stdev = sqrt(sum((x - sma) ** 2 for x in window) / length)
        mult = float(self.config.gc_mult)
        middle = self._ema
        return middle, middle + mult * stdev, middle - mult * stdev

    def _stoch_kd(self) -> tuple[float, float] | None:
        rsi_val = self._rsi.update(self._closes[-1])
        if rsi_val is None:
            return None
        self._rsi_hist.append(rsi_val)
        if len(self._rsi_hist) < int(self.config.stoch_length):
            return None
        window = list(self._rsi_hist)
        lo, hi = min(window), max(window)
        stoch_rsi = 0.0 if hi <= lo else 100.0 * (window[-1] - lo) / (hi - lo)
        self._stoch_raw_hist.append(stoch_rsi)
        if len(self._stoch_raw_hist) < int(self.config.smooth_k):
            return None
        k = sum(self._stoch_raw_hist) / len(self._stoch_raw_hist)
        self._k_hist.append(k)
        if len(self._k_hist) < int(self.config.smooth_d):
            return None
        d = sum(self._k_hist) / len(self._k_hist)
        return k, d

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        length = int(self.config.gc_length)
        alpha = 2.0 / (length + 1.0)
        self._closes.append(close)
        if self._ema is None:
            if len(self._closes) >= length:
                self._ema = sum(list(self._closes)[-length:]) / length
        else:
            self._ema = alpha * close + (1.0 - alpha) * self._ema
        channel = self._channel()
        stoch = self._stoch_kd()
        if channel is None or stoch is None:
            if channel is not None:
                _, upper, lower = channel
                self._prev_close = close
                self._prev_lower = lower
                self._prev_upper = upper
            return None
        _, upper, lower = channel
        k, d = stoch
        if prev_close is None or prev_lower is None or prev_upper is None:
            self._prev_close = close
            self._prev_lower = lower
            self._prev_upper = upper
            return None
        entry = _crossed_under(prev_close, prev_lower, close, lower) and k > d
        exit_sig = _crossed_over(prev_close, prev_upper, close, upper)
        self._prev_close = close
        self._prev_lower = lower
        self._prev_upper = upper
        if not trade:
            return None
        return {"entry": entry, "exit": exit_sig}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Completed-bar loss exit from the actual average entry price (restart safe)."""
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

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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


    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            )
        )

    def on_stop(self) -> None:
        self._exit_pending = False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._closes.clear()
        self._ema = None
        self._rsi.reset()
        self._rsi_hist.clear()
        self._stoch_raw_hist.clear()
        self._k_hist.clear()
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
