from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _HeikinAshiState:
    def __init__(self) -> None:
        self.prev_ha_open: float | None = None
        self.prev_ha_close: float | None = None

    def update(self, open_: float, high: float, low: float, close: float) -> float:
        ha_close = (open_ + high + low + close) / 4.0
        if self.prev_ha_open is None or self.prev_ha_close is None:
            ha_open = (open_ + close) / 2.0
        else:
            ha_open = (self.prev_ha_open + self.prev_ha_close) / 2.0
        self.prev_ha_open = ha_open
        self.prev_ha_close = ha_close
        return ha_close

    def reset(self) -> None:
        self.prev_ha_open = None
        self.prev_ha_close = None


class _MacdState:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.line = 0.0
        self.signal_line = 0.0

    def update(self, close: float) -> bool:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not (self._fast.initialized and self._slow.initialized):
            return False
        self.line = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.line)
        if not self._signal.initialized:
            return False
        self.signal_line = float(self._signal.value)
        return True

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()


STRATEGY_SLUG = "ha-ema-slow-cross-flip"


class HaEmaSlowCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ha_bar_spec: str = "30-MINUTE-LAST-EXTERNAL"
    ha_ema_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    macd_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    fast_ema_length: PositiveInt = 3
    slow_ema_length: PositiveInt = 10
    fast_ema_shift: PositiveInt = 1
    slow_ema_shift: PositiveInt = 1
    use_macd_filter: bool = False
    macd_shift: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HaEmaSlowCrossFlip(Strategy):
    """Heikin-Ashi fast/slow EMA cross flip with optional MACD filter.

    FMZ index 5517 (Moving-Average-Tracking-Trading-Strategy.md). Fast EMA on shifted
    higher-TF HA close crosses slow EMA on shifted chart HA close; optional MACD filter
    default off.     Source chart ``period: 3h`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 3h);
    ``res1=180`` (3h) → ``1-HOUR-LAST-EXTERNAL``; ``res=30`` unchanged.
    2026-08-21: ``fama=1`` on 180m rescaled to ``fast_ema_length=3`` on 1h HTF.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite cross closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed signal bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HaEmaSlowCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.ha_bar_type = BarType.from_str(f"{config.instrument_id}-{config.ha_bar_spec}")
        self.ha_ema_bar_type = BarType.from_str(f"{config.instrument_id}-{config.ha_ema_bar_spec}")
        self.macd_bar_type = BarType.from_str(f"{config.instrument_id}-{config.macd_bar_spec}")
        self._mid_ha = _HeikinAshiState()
        self._htf_ha = _HeikinAshiState()
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_length))
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_length))
        self._macd = _MacdState(12, 26, 9)
        self._mid_ha_close_history: list[float] = []
        self._htf_ha_close_history: list[float] = []
        self._chart_mid_ha_snapshots: list[float] = []
        self._chart_htf_ha_snapshots: list[float] = []
        self._macd_line_history: list[float] = []
        self._macd_signal_history: list[float] = []
        self._chart_macd_line_snapshots: list[float] = []
        self._chart_macd_signal_snapshots: list[float] = []
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.ha_bar_type, start=start)
        self.request_bars(self.ha_ema_bar_type, start=start)
        if self.config.use_macd_filter:
            self.request_bars(self.macd_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.ha_bar_type)
        self.subscribe_bars(self.ha_ema_bar_type)
        if self.config.use_macd_filter:
            self.subscribe_bars(self.macd_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.ha_bar_type:
            self._advance_mid_ha(data)
        elif data.bar_type == self.ha_ema_bar_type:
            self._advance_htf_ha(data)
        elif data.bar_type == self.macd_bar_type and self.config.use_macd_filter:
            self._advance_macd(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.ha_bar_type:
            self._advance_mid_ha(bar)
            return
        if bar.bar_type == self.ha_ema_bar_type:
            self._advance_htf_ha(bar)
            return
        if bar.bar_type == self.macd_bar_type and self.config.use_macd_filter:
            self._advance_macd(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        close = bar.close.as_double()
        if signals["long"] == signals["short"]:
            return
        side = OrderSide.BUY if signals["long"] else OrderSide.SELL
        if (signals["long"] and is_long) or (signals["short"] and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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
        """Stop is recomputed from the cached average fill, so it survives a restart."""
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

    def _shifted(self, history: list[float], shift: int) -> float | None:
        if len(history) <= shift:
            return None
        return history[-(shift + 1)]

    def _advance_mid_ha(self, bar: Bar) -> None:
        ha_close = self._mid_ha.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._mid_ha_close_history.append(ha_close)

    def _advance_htf_ha(self, bar: Bar) -> None:
        ha_close = self._htf_ha.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._htf_ha_close_history.append(ha_close)

    def _advance_macd(self, bar: Bar) -> None:
        if self._macd.update(bar.close.as_double()):
            self._macd_line_history.append(self._macd.line)
            self._macd_signal_history.append(self._macd.signal_line)

    def _snapshot_chart_feeds(self) -> None:
        if self._mid_ha_close_history:
            self._chart_mid_ha_snapshots.append(self._mid_ha_close_history[-1])
        if self._htf_ha_close_history:
            self._chart_htf_ha_snapshots.append(self._htf_ha_close_history[-1])
        if self.config.use_macd_filter and self._macd_line_history and self._macd_signal_history:
            self._chart_macd_line_snapshots.append(self._macd_line_history[-1])
            self._chart_macd_signal_snapshots.append(self._macd_signal_history[-1])

    def _macd_ok(self, *, long: bool) -> bool:
        if not self.config.use_macd_filter:
            return True
        macd_line = self._shifted(self._chart_macd_line_snapshots, int(self.config.macd_shift))
        macd_signal = self._shifted(self._chart_macd_signal_snapshots, int(self.config.macd_shift))
        if macd_line is None or macd_signal is None:
            return False
        return macd_line > macd_signal if long else macd_line < macd_signal

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        self._snapshot_chart_feeds()
        shifted_ha = self._shifted(self._chart_mid_ha_snapshots, int(self.config.slow_ema_shift))
        if shifted_ha is None or not self._chart_htf_ha_snapshots:
            return None

        self._slow_ema.update_raw(shifted_ha)
        fast_src = self._shifted(self._chart_htf_ha_snapshots, int(self.config.fast_ema_shift))
        if fast_src is None:
            return None
        self._fast_ema.update_raw(fast_src)

        if not (self._slow_ema.initialized and self._fast_ema.initialized):
            return None

        fast_val = float(self._fast_ema.value)
        slow_val = float(self._slow_ema.value)
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._prev_fast = fast_val
        self._prev_slow = slow_val

        if not trade or prev_fast is None or prev_slow is None:
            return None

        golong = _crossed_over(prev_fast, prev_slow, fast_val, slow_val) and self._macd_ok(long=True)
        goshort = _crossed_under(prev_fast, prev_slow, fast_val, slow_val) and self._macd_ok(long=False)
        return {"long": golong, "short": goshort}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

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
        self.unsubscribe_bars(self.ha_bar_type)
        self.unsubscribe_bars(self.ha_ema_bar_type)
        if self.config.use_macd_filter:
            self.unsubscribe_bars(self.macd_bar_type)

    def on_reset(self) -> None:
        self._mid_ha.reset()
        self._htf_ha.reset()
        self._slow_ema.reset()
        self._fast_ema.reset()
        self._macd.reset()
        self._mid_ha_close_history.clear()
        self._htf_ha_close_history.clear()
        self._chart_mid_ha_snapshots.clear()
        self._chart_htf_ha_snapshots.clear()
        self._macd_line_history.clear()
        self._macd_signal_history.clear()
        self._chart_macd_line_snapshots.clear()
        self._chart_macd_signal_snapshots.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._exit_pending = False
        self._deferred_entry = None
