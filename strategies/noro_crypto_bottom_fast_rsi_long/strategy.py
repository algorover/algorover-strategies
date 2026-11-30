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


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


STRATEGY_SLUG = "noro-crypto-bottom-fast-rsi-long"


class NoroCryptoBottomFastRsiLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_rsi_length: PositiveInt = 2
    fast_rsi_threshold: PositiveFloat = 10.0
    close_mac_length: PositiveInt = 10
    len_sma_length: PositiveInt = 100
    len_expansion_mult: PositiveFloat = 3.0
    exit_ma_length: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class NoroCryptoBottomFastRsiLong(Strategy):
    """Noro CryptoBottom fast-RSI expansion long; exit when high exceeds SMA5.

    FMZ index 4551 (底部跟随交易策略Bottom-Following-Trading-Strategy.md).
    Executable Pine: bearish bar, ``abs(close-sma(close,10)) > sma(len,100)*3``,
    ``min(open,close) < min[1]``, ``fastrsi < 10``. Exit is
    ``strategy.entry("Exit", strategy.short, 0)`` when ``high > sma(close,5)`` —
    qty 0 short closes the long only, no flip. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Managed ``order_fraction`` sizing replaces 100% equity qty.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate, percent stop
    from the actual average entry with an exit latch, reduce-only exits.
    """

    def __init__(self, config: NoroCryptoBottomFastRsiLongConfig) -> None:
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
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        if self._risk_exit(bar):
            return
        if signals is None:
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if signals["enter"] and not is_long and not self._has_pending():
            self._enter(close)
            is_long = True
        if signals["exit"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        close = bar.close.as_double()
        self._close_mac.update_raw(close)
        self._exit_ma.update_raw(close)
        fast_rsi = self._fast_rsi(close)
        if not self._close_mac.initialized or not self._exit_ma.initialized:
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
        )
        exit_signal = high > float(self._exit_ma.value)
        if not trade:
            return None
        return {"enter": enter, "exit": exit_signal}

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._close_mac.reset()
        self._exit_ma.reset()
        self._len_values.clear()
        self._prev_close = None
        self._fast_up = None
        self._fast_down = None
        self._up_seed.clear()
        self._down_seed.clear()
        self._prev_min_body = None
