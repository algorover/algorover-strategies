from __future__ import annotations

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
from nautilus_trader.indicators import ExponentialMovingAverage, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mtf-macd-momentum-breakout-long"
MIN_STOP_LOSS_PCT = 0.1


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class _MacdTracker:
    def __init__(self, fast: int, slow: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._prev: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        macd = float(self._fast.value) - float(self._slow.value)
        self.value = macd

    def uptick(self, *, allow_equal: bool = False) -> bool:
        if self.value is None or self._prev is None:
            if self.value is not None:
                self._prev = self.value
            return False
        if allow_equal:
            tick = self.value >= self._prev
        else:
            tick = self.value > self._prev
        self._prev = self.value
        return tick


class MtfMacdMomentumBreakoutLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    macd_mid_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    macd_slow_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    rsi_period: PositiveInt = 14
    rsi_threshold: PositiveFloat = 60.0
    adx_period: PositiveInt = 14
    adx_threshold: PositiveFloat = 12.0
    stoch_length: PositiveInt = 14
    stoch_smooth_k: PositiveInt = 3
    stoch_smooth_d: PositiveInt = 3
    bb_period: PositiveInt = 20
    bb_std: PositiveFloat = 2.0
    exit_ema_period: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfMacdMomentumBreakoutLong(Strategy):
    """MTF MACD momentum confluence long with EMA exit.

    FMZ index 4118 (multiple-technical-indicators-Momentum-Breakout-Strategy.md).
    Long when 5m/15m/1h MACD lines rise, RSI>60, ADX>=12, stochastic K>D and
    Bollinger upper band rises; exit when close falls below EMA(5) on chart TF.
    Source backtest ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``; MACD pulled from
    5m/15m/1h via ``request.security`` equivalents.

    2026-08-18: fix ADX to match Pine ``ta.dmi(14,14)`` Wilder RMA instead of
    single-bar DX from SMA-smoothed DM.

    Managed runtime contract: every long opening is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (long only, no
    adds). The EMA exit is a signal exit, not a loss bound; a percent stop from the
    actual average entry (``stop_loss_pct``) is checked on completed bars and
    latches: cancel open orders and keep closing reduce-only until actually flat.
    Nautilus RSI is 0-1 while ``rsi_threshold`` is on the Pine 0-100 scale; the
    comparison is kept unchanged per owner decision (declared in the manifest).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, percent stop and exit
    latch.
    """

    def __init__(self, config: MtfMacdMomentumBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._macd_bars = (
            _derive_bar_type(config.instrument_id, config.macd_fast_bar_spec),
            _derive_bar_type(config.instrument_id, config.macd_mid_bar_spec),
            _derive_bar_type(config.instrument_id, config.macd_slow_bar_spec),
        )
        self._macd_trackers = tuple(
            _MacdTracker(int(config.macd_fast), int(config.macd_slow)) for _ in range(3)
        )
        self._rsi = RelativeStrengthIndex(int(config.rsi_period))
        self._tr_rma: float | None = None
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._adx_rma: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._stoch_raw_window: list[float] = []
        self._stoch_hl_window: list[tuple[float, float, float]] = []
        self._stoch_d_window: list[float] = []
        self._stoch_k_val: float | None = None
        self._stoch_d_val: float | None = None
        self._bb_window: list[float] = []
        self._prev_bb_upper: float | None = None
        self._exit_ema = ExponentialMovingAverage(int(config.exit_ema_period))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        seen: set[BarType] = set()
        for bar_type in (self.signal_bar_type, *self._macd_bars):
            if bar_type in seen:
                continue
            seen.add(bar_type)
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type in self._macd_bars:
            idx = self._macd_bars.index(data.bar_type)
            self._macd_trackers[idx].update(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type in self._macd_bars:
            idx = self._macd_bars.index(bar.bar_type)
            self._macd_trackers[idx].update(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        trade_id = self.config.instrument_id
        signals = self._advance_signal(bar, trade=True)
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, exit_sig = signals
        if is_long and exit_sig:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if long_sig and not is_long and not is_short:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._update_adx(high, low, close)
        self._update_stoch(high, low, close)
        self._rsi.update_raw(close)
        bb_upper = self._bb_upper(close)
        self._exit_ema.update_raw(close)

        if bb_upper is None:
            return None
        if not all(
            tracker.value is not None and tracker._prev is not None
            for tracker in self._macd_trackers
        ):
            return None
        if not self._rsi.initialized or not self._exit_ema.initialized:
            return None
        if self._stoch_k_val is None or self._stoch_d_val is None:
            return None
        if self._prev_bb_upper is None:
            self._prev_bb_upper = bb_upper
            return None

        macd_upticks = (
            self._macd_trackers[0].uptick()
            and self._macd_trackers[1].uptick()
            and self._macd_trackers[2].uptick(allow_equal=True)
        )
        rsi_strong = float(self._rsi.value) > float(self.config.rsi_threshold)
        adx_strong = (
            self._adx_rma is not None and self._adx_rma >= float(self.config.adx_threshold)
        )
        stoch_pco = self._stoch_k_val > self._stoch_d_val
        bb_rising = bb_upper > self._prev_bb_upper
        self._prev_bb_upper = bb_upper

        long_condition = macd_upticks and rsi_strong and adx_strong and stoch_pco and bb_rising
        exit_condition = close < float(self._exit_ema.value)
        if not trade:
            return None
        return long_condition, exit_condition

    def _update_adx(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None or self._prev_low is None or self._prev_close is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return
        up_move = high - self._prev_high
        down_move = self._prev_low - low
        plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
        minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        period = int(self.config.adx_period)
        self._tr_rma = _rma_step(self._tr_rma, tr, period)
        self._plus_rma = _rma_step(self._plus_rma, plus_dm, period)
        self._minus_rma = _rma_step(self._minus_rma, minus_dm, period)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if self._tr_rma is None or self._tr_rma <= 0.0:
            return
        di_plus = 100.0 * self._plus_rma / self._tr_rma
        di_minus = 100.0 * self._minus_rma / self._tr_rma
        denom = di_plus + di_minus
        dx = 100.0 * abs(di_plus - di_minus) / (denom if denom else 1.0)
        self._adx_rma = _rma_step(self._adx_rma, dx, period)

    def _bb_upper(self, close: float) -> float | None:
        period = int(self.config.bb_period)
        self._bb_window.append(close)
        if len(self._bb_window) > period:
            self._bb_window = self._bb_window[-period:]
        if len(self._bb_window) < period:
            return None
        sma = sum(self._bb_window) / period
        variance = sum((x - sma) ** 2 for x in self._bb_window) / period
        return sma + float(self.config.bb_std) * variance**0.5

    def _update_stoch(self, high: float, low: float, close: float) -> None:
        length = int(self.config.stoch_length)
        smooth_k = int(self.config.stoch_smooth_k)
        smooth_d = int(self.config.stoch_smooth_d)
        self._stoch_hl_window.append((high, low, close))
        if len(self._stoch_hl_window) > length:
            self._stoch_hl_window = self._stoch_hl_window[-length:]
        if len(self._stoch_hl_window) < length:
            return
        hh = max(x[0] for x in self._stoch_hl_window)
        ll = min(x[1] for x in self._stoch_hl_window)
        raw = 0.0 if hh == ll else 100.0 * (close - ll) / (hh - ll)
        self._stoch_raw_window.append(raw)
        if len(self._stoch_raw_window) > smooth_k:
            self._stoch_raw_window = self._stoch_raw_window[-smooth_k:]
        if len(self._stoch_raw_window) < smooth_k:
            return
        k_val = sum(self._stoch_raw_window) / smooth_k
        self._stoch_d_window.append(k_val)
        if len(self._stoch_d_window) > smooth_d:
            self._stoch_d_window = self._stoch_d_window[-smooth_d:]
        if len(self._stoch_d_window) < smooth_d:
            return
        self._stoch_k_val = k_val
        self._stoch_d_val = sum(self._stoch_d_window) / smooth_d

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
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
        seen: set[BarType] = set()
        for bar_type in (self.signal_bar_type, *self._macd_bars):
            if bar_type in seen:
                continue
            seen.add(bar_type)
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._tr_rma = None
        self._plus_rma = None
        self._minus_rma = None
        self._adx_rma = None
        self._stoch_raw_window.clear()
        self._stoch_hl_window.clear()
        self._stoch_d_window.clear()
        self._stoch_k_val = None
        self._stoch_d_val = None
        self._bb_window.clear()
        self._prev_bb_upper = None
