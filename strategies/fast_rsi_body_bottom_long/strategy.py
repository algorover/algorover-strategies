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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fast-rsi-body-bottom-long"


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class FastRsiBodyBottomLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_rsi_length: PositiveInt = 2
    fast_rsi_threshold: PositiveFloat = 10.0
    body_ma_length: PositiveInt = 10
    body_expansion_mult: PositiveFloat = 1.5
    close_mac_length: PositiveInt = 10
    len_sma_length: PositiveInt = 100
    len_expansion_mult: PositiveFloat = 2.0
    exit_ma_length: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FastRsiBodyBottomLong(Strategy):
    """Long-only fast RSI plus bearish body expansion bottom entry.

    FMZ index 3393 (Quantitative-Trading-Strategy-for-Bottom-Reversal.md). Entry when
    bearish bar, ``len > sma(len,100)*2``, lower wick progression, ``fastrsi < 10``,
    and ``body > sma(body,10)*1.5``. Exit when ``high > sma(close,5)`` with bullish
    expanded body. Source ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL``.

    Managed runtime contract: one long netting position. Openings are sized by
    the shared capital-fraction decision against the Runtime exposure snapshot.
    The added ``stop_loss_pct`` loss exit (not in the source) is measured from
    the actual average fill on completed bars; a hit cancels orders and latches
    reduce-only closes until actually flat.
    """

    def __init__(self, config: FastRsiBodyBottomLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._body_ma = SimpleMovingAverage(int(config.body_ma_length))
        self._close_mac = SimpleMovingAverage(int(config.close_mac_length))
        self._exit_ma = SimpleMovingAverage(int(config.exit_ma_length))
        self._len_values: deque[float] = deque(maxlen=int(config.len_sma_length))
        self._prev_close: float | None = None
        self._fast_up: float | None = None
        self._fast_down: float | None = None
        self._up_seed: deque[float] = deque(maxlen=int(config.fast_rsi_length))
        self._down_seed: deque[float] = deque(maxlen=int(config.fast_rsi_length))
        self._prev_min_body: float | None = None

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar=bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not self._exit_pending and (is_long or is_short) and self._stop_hit(
            bar.low.as_double(), is_short=is_short,
        ):
            self._exit_pending = True
        if self._exit_pending:
            # No entry on the exit path, even once the latch releases.
            self._run_exit_latch(is_long, is_short)
            return
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        if is_long and signals["exit"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signals["enter"] and not is_long:
            self._enter(close)

    def _stop_hit(self, low: float, *, is_short: bool) -> bool:
        """Long percent stop from the actual average fill; a missing fill or short latches an exit."""
        entry = self._average_fill()
        if entry is None or is_short:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _fast_rsi(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        up = max(change, 0.0)
        down = max(-change, 0.0)
        period = int(self.config.fast_rsi_length)
        if self._fast_up is None:
            self._up_seed.append(up)
            self._down_seed.append(down)
            if len(self._up_seed) < period:
                return None
            self._fast_up = sum(self._up_seed) / period
            self._fast_down = sum(self._down_seed) / period
        else:
            self._fast_up = _rma_step(self._fast_up, up, period)
            self._fast_down = _rma_step(self._fast_down, down, period)
        if self._fast_down == 0.0:
            return 100.0 if self._fast_up > 0.0 else 0.0
        if self._fast_up == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + self._fast_up / self._fast_down)

    def _advance(self, *, bar: Bar, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        body = abs(close - open_)
        self._body_ma.update_raw(body)
        self._close_mac.update_raw(close)
        self._exit_ma.update_raw(close)

        fast_rsi = self._fast_rsi(close)
        if not self._body_ma.initialized or not self._close_mac.initialized or not self._exit_ma.initialized:
            return None
        mac = float(self._close_mac.value)
        length_dev = abs(close - mac)
        self._len_values.append(length_dev)
        if len(self._len_values) < int(self.config.len_sma_length):
            return None
        len_sma = sum(self._len_values) / len(self._len_values)
        min_body = min(open_, close)
        prev_min = self._prev_min_body
        self._prev_min_body = min_body

        if fast_rsi is None or prev_min is None:
            return None

        enter = (
            close < open_
            and length_dev > len_sma * float(self.config.len_expansion_mult)
            and min_body < prev_min
            and fast_rsi < float(self.config.fast_rsi_threshold)
            and body > float(self._body_ma.value) * float(self.config.body_expansion_mult)
        )
        exit_signal = (
            high > float(self._exit_ma.value)
            and close > open_
            and body > float(self._body_ma.value)
        )
        if not trade:
            return None
        return {"enter": enter, "exit": exit_signal}

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._body_ma.reset()
        self._close_mac.reset()
        self._exit_ma.reset()
        self._len_values.clear()
        self._prev_close = None
        self._fast_up = None
        self._fast_down = None
        self._up_seed.clear()
        self._down_seed.clear()
        self._prev_min_body = None
        self._exit_pending = False
