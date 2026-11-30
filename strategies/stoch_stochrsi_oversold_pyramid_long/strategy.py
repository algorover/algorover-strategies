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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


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


STRATEGY_SLUG = "stoch-stochrsi-oversold-pyramid-long"


class StochStochrsiOversoldPyramidLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period_k: PositiveInt = 66
    smooth_k: PositiveInt = 3
    period_d: PositiveInt = 3
    period_rsi: PositiveInt = 14
    oversold: PositiveInt = 20
    overbought: PositiveInt = 99
    max_entries: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 12.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class StochStochrsiOversoldPyramidLong(Strategy):
    """Stochastic + StochRSI oversold crossover pyramid long with overbought exit.

    FMZ index 3882 (Multi-Level-Oversold-Oscillator-Buy-Strategy.md).
    Executable Pine: ``crossover(kr, d)`` when both ``kr < OS`` and ``k < OS``;
    ``strategy.close_all`` when ``kr >= OB``. Pyramiding 3 with ~20% per add.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3. Each leg is one managed
    ``order_fraction`` of ``initial_capital x leverage`` (replacing the account-balance
    ``notional_fraction``) sized through the shared capital-fraction decision with the
    Runtime exposure snapshot. Legs are added across bars only with nothing pending, so
    the snapshot counts every earlier filled leg; the source bounds legs by
    ``max_entries`` and ``order_fraction x max_entries`` must fit the envelope. Added
    ``stop_loss_pct`` loss exit from the actual average fill on completed bars; it (or a
    position without an average entry, e.g. after a restart) cancels open orders and
    latches reduce-only closes until flat.
    """

    def __init__(self, config: StochStochrsiOversoldPyramidLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_entries) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_entries exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        stoch_len = int(config.period_k)
        self._highs: deque[float] = deque(maxlen=stoch_len)
        self._lows: deque[float] = deque(maxlen=stoch_len)
        self._closes: deque[float] = deque(maxlen=stoch_len)
        self._raw_k_window: deque[float] = deque(maxlen=int(config.smooth_k))
        self._rsi = _WilderRsi(int(config.period_rsi))
        self._rsi_hist: deque[float] = deque(maxlen=stoch_len)
        self._raw_kr_window: deque[float] = deque(maxlen=int(config.smooth_k))
        self._d_hist: deque[float] = deque(maxlen=int(config.period_d))
        self._prev_kr: float | None = None
        self._prev_d: float | None = None
        self._entry_count = 0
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
        # Source behaviour: indicators do not advance while an order is pending.
        signals = None if pending else self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if not is_long and not pending and not self._exit_pending:
            self._entry_count = 0
        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            self._entry_count = 0
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        if signals["exit"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_count = 0
            return
        if signals["entry"] and self._entry_count < int(self.config.max_entries):
            if self._enter(bar.close.as_double()):
                self._entry_count += 1

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        """Long percent stop from the actual average fill, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _stoch_price(self) -> float | None:
        if len(self._highs) < self._highs.maxlen or len(self._lows) < self._lows.maxlen:
            return None
        hi = max(self._highs)
        lo = min(self._lows)
        close = self._closes[-1]
        if hi <= lo:
            return 0.0
        return 100.0 * (close - lo) / (hi - lo)

    def _stoch_series(self, values: deque[float]) -> float | None:
        if len(values) < values.maxlen:
            return None
        window = list(values)
        lo = min(window)
        hi = max(window)
        if hi <= lo:
            return 0.0
        return 100.0 * (window[-1] - lo) / (hi - lo)

    def _sma(self, values: deque[float]) -> float | None:
        if len(values) < values.maxlen:
            return None
        return sum(values) / len(values)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        raw_stoch = self._stoch_price()
        if raw_stoch is None:
            return None
        self._raw_k_window.append(raw_stoch)
        k = self._sma(self._raw_k_window)
        rsi = self._rsi.update(close)
        kr = d = None
        if rsi is not None:
            self._rsi_hist.append(rsi)
            raw_kr = self._stoch_series(self._rsi_hist)
            if raw_kr is not None:
                self._raw_kr_window.append(raw_kr)
                kr = self._sma(self._raw_kr_window)
                if kr is not None:
                    self._d_hist.append(kr)
                    d = self._sma(self._d_hist)
        if k is None or kr is None or d is None or not trade:
            return None
        prior_kr = self._prev_kr
        prior_d = self._prev_d
        self._prev_kr = kr
        self._prev_d = d
        if prior_kr is None or prior_d is None:
            return None
        os_level = float(self.config.oversold)
        ob_level = float(self.config.overbought)
        entry = _crossed_over(prior_kr, prior_d, kr, d) and kr < os_level and k < os_level
        exit_sig = kr >= ob_level
        return {"entry": entry, "exit": exit_sig}

    def _enter(self, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_k_window.clear()
        self._rsi = _WilderRsi(int(self.config.period_rsi))
        self._rsi_hist.clear()
        self._raw_kr_window.clear()
        self._d_hist.clear()
        self._prev_kr = None
        self._prev_d = None
        self._entry_count = 0
