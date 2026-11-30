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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "wick-length-ma-hold-long"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def wma(values: list[float], length: int) -> float:
    window = values[-length:]
    weights = range(1, len(window) + 1)
    return sum(value * weight for value, weight in zip(window, weights, strict=True)) / sum(weights)


class WickLengthMaHoldLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 20
    ma_type: str = "VWMA"
    ma_offset_pct: PositiveFloat = 0.002
    hold_periods: PositiveInt = 18
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class WickLengthMaHoldLong(Strategy):
    """Long when total candle wick length exceeds an offset moving average, timed exit.

    FMZ index 3602 — 基于蜡烛线影线长度的量化趋势捕捉策略Quantitative-Trend-Capture-Strategy-Based-on-Candlestick-Wick-Length-Analysis.md.
    Pine compares upper+lower wick length to VWMA plus a point offset; point offset converted to
    ``ma_offset_pct`` of close for crypto portability. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit
    (not in the source) closes reduce-only when a completed bar breaches the percentage
    from the actual average entry price (``avg_px_open``), then latches (cancel open
    orders, keep closing) until flat with nothing pending. The timed exit is unchanged.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: WickLengthMaHoldLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.ma_type not in {"SMA", "EMA", "WMA", "VWMA"}:
            raise ValueError("ma_type must be SMA, EMA, WMA, or VWMA")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._wick_hist: deque[float] = deque(maxlen=int(config.ma_length))
        self._volume_hist: deque[float] = deque(maxlen=int(config.ma_length))
        self._ema: float | None = None
        self._bars_in_position = 0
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
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = (
            in_position
            and not self._exit_pending
            and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        )
        if self._exit_pending or stop_hit:
            self._bars_in_position = 0
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None:
            return

        enter_long, exit_long = signals
        close = bar.close.as_double()
        if exit_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._bars_in_position = 0
            return
        if enter_long and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, close)
            self._bars_in_position = 0
        elif is_long:
            self._bars_in_position += 1
            if self._bars_in_position >= int(self.config.hold_periods):
                self.close_all_positions(trade_id, reduce_only=True)
                self._bars_in_position = 0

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, compared scaled by 100."""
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
        # Long-only strategy: an unexpected short is closed immediately.
        return True

    def _wick_ma(self) -> float | None:
        length = int(self.config.ma_length)
        if len(self._wick_hist) < length:
            return None
        values = list(self._wick_hist)
        if self.config.ma_type == "SMA":
            return sum(values[-length:]) / length
        if self.config.ma_type == "EMA":
            assert self._ema is not None
            return self._ema
        if self.config.ma_type == "WMA":
            return wma(values, length)
        volumes = list(self._volume_hist)[-length:]
        wicks = values[-length:]
        vol_sum = sum(volumes)
        if vol_sum <= 0.0:
            return sum(wicks) / length
        return sum(wick * vol for wick, vol in zip(wicks, volumes, strict=True)) / vol_sum

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        upper = high - max(close, open_px)
        lower = min(close, open_px) - low
        total_wick = upper + lower
        self._wick_hist.append(total_wick)
        self._volume_hist.append(volume)
        self._ema = ema_next(self._ema, total_wick, int(self.config.ma_length))
        ma = self._wick_ma()
        if ma is None:
            return None
        ma_with_offset = ma + close * float(self.config.ma_offset_pct)
        enter_long = total_wick > ma_with_offset
        if not trade:
            return (False, False)
        return enter_long, False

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
        self._bars_in_position = 0
        self._wick_hist.clear()
        self._volume_hist.clear()
        self._ema = None
