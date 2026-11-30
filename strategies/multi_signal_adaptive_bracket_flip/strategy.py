from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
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
from nautilus_trader.indicators import (
    AverageTrueRange,
    ExponentialMovingAverage,
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "multi-signal-adaptive-bracket-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = float(self.fast.value) - float(self.slow.value)
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MultiSignalAdaptiveBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    ema_fast: PositiveInt = 9
    ema_slow: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    volume_ma_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.02
    use_ema: bool = True
    use_rsi: bool = True
    use_macd: bool = True
    use_volume_filter: bool = True
    use_higher_tf: bool = True
    signal_mode_all: bool = False
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class MultiSignalAdaptiveBracketFlip(Strategy):
    """EMA, RSI, and MACD any-mode flip with volume and HTF EMA filters.

    FMZ index 3745 (多信号组合自适应交易策略-Multi-Signal-Adaptive-Trading-Strategy.md).
    Pine ``buySignal`` opens long and ``sellSignal`` opens short with percent SL/TP
    brackets. Default ``mode`` is Any; filters require volume above its SMA and
    daily close above/below HTF EMA(21). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``; HTF ``60`` → ``1-HOUR-LAST-EXTERNAL``. ATR trailing
    from Pine is omitted; fixed percent brackets remain. Pine ``posPct`` is
    replaced by managed capital-fraction sizing.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot; the bracket stop and target are
    reduce-only venue orders. An opposite signal closes the open position
    reduce-only first and opens the new bracket only after ``on_position_closed``
    proves the account flat with no pending orders. A position with no live bracket
    (e.g. after a restart) is stopped from the actual average entry at
    ``stop_loss_pct`` on completed bars; a position without a strategy record is
    closed. Exits latch: cancel open orders and keep closing reduce-only until flat.
    Nautilus RSI is 0-1 while the RSI thresholds use the Pine 0-100 scale; the
    comparison is kept unchanged per owner decision (declared in the manifest).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, restart stop and exit latch.
    """

    def __init__(self, config: MultiSignalAdaptiveBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast >= config.ema_slow:
            raise ValueError("ema_fast must be less than ema_slow")
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= float(config.stop_loss_pct) < 1.0:
            raise ValueError("stop_loss_pct must be in [0.001, 1)")
        if float(config.take_profit_pct) <= 0.0:
            raise ValueError("take_profit_pct must be positive")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._vol_ma = SimpleMovingAverage(int(config.volume_ma_length))
        self._htf_ema = ExponentialMovingAverage(int(config.ema_slow))
        self._htf_ready = False
        self._prev_ema_fast: float | None = None
        self._prev_ema_slow: float | None = None
        self._prev_macd_line: float | None = None
        self._prev_signal_line: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance_signal(data, trade=False)
            elif data.bar_type == self.htf_bar_type:
                self._advance_htf(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        # Source: live bracket orders (or any pending order) pause signal updates.
        if self._has_pending():
            return
        signals = self._advance_signal(bar, trade=True)
        if in_position and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long):
            # No live bracket protects this position (e.g. restart): stop from the average entry.
            self._latch_exit(True)
            return
        if signals is None:
            return
        buy_signal, sell_signal = signals
        close = bar.close.as_double()
        # Opposite signal closes first; the new bracket opens only when flat.
        if buy_signal:
            if not is_long:
                self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif sell_signal:
            if not is_short:
                self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _advance_htf(self, close: float) -> None:
        self._htf_ema.update_raw(close)
        self._htf_ready = self._htf_ema.initialized

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._macd.update_raw(close)
        self._vol_ma.update_raw(volume)

        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._rsi.initialized
            and self._macd.initialized
            and self._vol_ma.initialized
        ):
            return None
        if self.config.use_higher_tf and not self._htf_ready:
            return None

        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)
        rsi_val = float(self._rsi.value)
        macd_line = self._macd.line
        signal_line = float(self._macd.signal.value)

        ema_up = False
        ema_down = False
        macd_buy = False
        macd_sell = False
        if self._prev_ema_fast is not None and self._prev_ema_slow is not None:
            ema_up = crossed_over(self._prev_ema_fast, self._prev_ema_slow, ema_fast, ema_slow)
            ema_down = crossed_under(self._prev_ema_fast, self._prev_ema_slow, ema_fast, ema_slow)
        if self._prev_macd_line is not None and self._prev_signal_line is not None:
            macd_buy = crossed_over(self._prev_macd_line, self._prev_signal_line, macd_line, signal_line)
            macd_sell = crossed_under(self._prev_macd_line, self._prev_signal_line, macd_line, signal_line)

        self._prev_ema_fast = ema_fast
        self._prev_ema_slow = ema_slow
        self._prev_macd_line = macd_line
        self._prev_signal_line = signal_line

        if not trade:
            return None

        cfg = self.config
        rsi_buy = rsi_val < float(cfg.rsi_oversold)
        rsi_sell = rsi_val > float(cfg.rsi_overbought)
        buy_parts = [
            cfg.use_ema and ema_up,
            cfg.use_rsi and rsi_buy,
            cfg.use_macd and macd_buy,
        ]
        sell_parts = [
            cfg.use_ema and ema_down,
            cfg.use_rsi and rsi_sell,
            cfg.use_macd and macd_sell,
        ]
        if cfg.signal_mode_all:
            enabled = [cfg.use_ema, cfg.use_rsi, cfg.use_macd]
            buy_base = all((part or not flag) for part, flag in zip(buy_parts, enabled, strict=True))
            sell_base = all((part or not flag) for part, flag in zip(sell_parts, enabled, strict=True))
        else:
            buy_base = any(buy_parts)
            sell_base = any(sell_parts)

        vol_ok = (not cfg.use_volume_filter) or volume > float(self._vol_ma.value)
        htf_ema = float(self._htf_ema.value)
        htf_long_ok = (not cfg.use_higher_tf) or close > htf_ema
        htf_short_ok = (not cfg.use_higher_tf) or close < htf_ema
        return buy_base and vol_ok and htf_long_ok, sell_base and vol_ok and htf_short_ok

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, close: float) -> None:
        """Market entry with reduce-only venue stop and take-profit children."""
        assert self.instrument is not None
        quantity = self._qty(close)
        if quantity is None:
            return
        sl_pct = float(self.config.stop_loss_pct)
        tp_pct = float(self.config.take_profit_pct)
        if side == OrderSide.BUY:
            stop = close * (1.0 - sl_pct)
            target = close * (1.0 + tp_pct)
        else:
            stop = close * (1.0 + sl_pct)
            target = close * (1.0 - tp_pct)
        try:
            order_list = contingent_orders(self).submit_bracket(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                tp_price=self.instrument.make_price(target),
                tp_post_only=False,
                sl_trigger_price=self.instrument.make_price(stop),
            )
        except ValueError as exc:
            self.log.warning(f"Bracket rejected: {exc}")
            return

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Fallback percent stop from the actual average entry, scaled by 100.

        Used only while no bracket order is live (e.g. after a restart).
        """
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct) * 100.0
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._rsi.reset()
        self._macd.reset()
        self._vol_ma.reset()
        self._htf_ema.reset()
        self._htf_ready = False
        self._prev_ema_fast = None
        self._prev_ema_slow = None
        self._prev_macd_line = None
        self._prev_signal_line = None
