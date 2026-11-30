from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "tema-hma-vwmacd-short-bracket"


class _WmaStream:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        denom = self.period * (self.period + 1) / 2.0
        return sum((index + 1) * item for index, item in enumerate(self._values)) / denom


class _HmaStream:
    def __init__(self, period: int) -> None:
        half = max(1, period // 2)
        root = max(1, round(period**0.5))
        self._half = _WmaStream(half)
        self._full = _WmaStream(period)
        self._root = _WmaStream(root)

    def update(self, value: float) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        if half is None or full is None:
            return None
        return self._root.update(2.0 * half - full)


class _TemaStream:
    def __init__(self, length: int) -> None:
        self._e1 = ExponentialMovingAverage(length)
        self._e2 = ExponentialMovingAverage(length)
        self._e3 = ExponentialMovingAverage(length)

    def update(self, value: float) -> float | None:
        self._e1.update_raw(value)
        if not self._e1.initialized:
            return None
        self._e2.update_raw(float(self._e1.value))
        if not self._e2.initialized:
            return None
        self._e3.update_raw(float(self._e2.value))
        if not self._e3.initialized:
            return None
        return 3.0 * float(self._e1.value) - 3.0 * float(self._e2.value) + float(self._e3.value)


class TemaHmaVwmacdShortBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vwmacd_slow_period: PositiveInt = 13
    vwmacd_fast_period: PositiveInt = 21
    vwmacd_signal_period: PositiveInt = 5
    hma_length: PositiveInt = 400
    fast_tema_length: PositiveInt = 5
    slow_tema_length: PositiveInt = 8
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 4.0
    warmup_days: PositiveInt = 500
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TemaHmaVwmacdShortBracket(Strategy):
    """VWMACD + HMA + TEMA short-only with percent bracket.

    FMZ index 5691 (高低TEMA平均值震荡策略). Executable Pine: short when
    VWMACD histogram < 0, HMA(400) > close, fast TEMA < slow TEMA on hlc3;
    close on histogram > 0, HMA < close, or TEMA spread crossover up; TP 1% /
    SL 4%. Uses incremental ``_HmaStream``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The 1% target / 4% stop bracket is measured from the actual average entry
    (``avg_px_open``) on completed bars, so it survives a restart; a hit cancels open
    orders and latches reduce-only closes until flat with nothing pending (no entry on
    that bar). A position without a strategy record, or an unexpected long, is closed
    the same way.
    """

    def __init__(self, config: TemaHmaVwmacdShortBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.take_profit_pct <= 0.0:
            raise ValueError("take_profit_pct must be positive")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        slow = int(config.vwmacd_slow_period)
        fast = int(config.vwmacd_fast_period)
        signal = int(config.vwmacd_signal_period)
        self._vol_price_fast = ExponentialMovingAverage(fast)
        self._vol_fast = ExponentialMovingAverage(fast)
        self._vol_price_slow = ExponentialMovingAverage(slow)
        self._vol_slow = ExponentialMovingAverage(slow)
        self._macd_signal = ExponentialMovingAverage(signal)
        self._hma = _HmaStream(int(config.hma_length))
        self._fast_tema = _TemaStream(int(config.fast_tema_length))
        self._slow_tema = _TemaStream(int(config.slow_tema_length))
        self._prev_tm: float | None = None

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
        state = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            is_short = False
        if state is None:
            return
        if state["exit_short"] and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if state["short_entry"] and not is_short:
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hlc3 = (high + low + close) / 3.0

        vol_price = volume * close
        self._vol_price_fast.update_raw(vol_price)
        self._vol_fast.update_raw(volume)
        self._vol_price_slow.update_raw(vol_price)
        self._vol_slow.update_raw(volume)
        if not all(
            (
                self._vol_price_fast.initialized,
                self._vol_fast.initialized,
                self._vol_price_slow.initialized,
                self._vol_slow.initialized,
            )
        ):
            return None

        fast_vwap = float(self._vol_price_fast.value) / float(self._vol_fast.value)
        slow_vwap = float(self._vol_price_slow.value) / float(self._vol_slow.value)
        macd = slow_vwap - fast_vwap
        self._macd_signal.update_raw(macd)
        if not self._macd_signal.initialized:
            return None
        hist = macd - float(self._macd_signal.value)

        hullma = self._hma.update(close)
        tema1 = self._fast_tema.update(hlc3)
        tema2 = self._slow_tema.update(hlc3)
        if hullma is None or tema1 is None or tema2 is None:
            return None

        tm = tema1 - tema2
        tm_cross_up = self._prev_tm is not None and self._prev_tm <= 0.0 < tm
        self._prev_tm = tm

        short_entry = hist < 0.0 and hullma > close and tema1 < tema2
        exit_short = hist > 0.0 or hullma < close or tm_cross_up

        if not trade:
            return None
        return {"short_entry": short_entry, "exit_short": exit_short}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source target/stop bracket from the actual average fill (restart-safe)."""
        if is_long:
            # Short-only strategy: an unexpected long is closed, never held.
            return True
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        return high * 100.0 >= entry * (100.0 + sl) or low * 100.0 <= entry * (100.0 - tp)

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None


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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_tm = None
        self._exit_pending = False
