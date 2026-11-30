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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "imacd-ichimoku-ema-tree"


def stop_breached(side: int, average_entry: float | None, high: float, low: float, stop_loss_pct: float) -> bool:
    """Percent stop from the actual average fill, compared scaled by 100; unknown entry fails closed."""
    if side == 0:
        return False
    if average_entry is None or average_entry <= 0.0:
        return True
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def smma_next(prev: float | None, value: float, period: int, seed: deque[float]) -> float | None:
    if prev is None:
        seed.append(value)
        if len(seed) < period:
            return None
        return sum(seed) / period
    return (prev * (period - 1) + value) / period


def zlema_next(
    prev_ema1: float | None,
    prev_ema2: float | None,
    value: float,
    period: int,
) -> tuple[float, float, float]:
    ema1 = ema_next(prev_ema1, value, period)
    ema2 = ema_next(prev_ema2, ema1, period)
    return ema1, ema2, ema1 + (ema1 - ema2)


class ImacdIchimokuEmaTreeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length_ma: PositiveInt = 34
    length_signal: PositiveInt = 9
    conversion_periods: PositiveInt = 9
    base_periods: PositiveInt = 26
    leading_span_b_periods: PositiveInt = 52
    displacement: PositiveInt = 26
    ema_length: PositiveInt = 40
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ImacdIchimokuEmaTree(Strategy):
    """IMACD color tree with Ichimoku cloud and EMA filter.

    FMZ index 3910. Long when IMACD bright-green (ohlc4 above ZLEMA and SMMA high)
    and EMA above displaced cloud top; short when IMACD red (ohlc4 below SMMA low)
    and EMA below displaced cloud bottom. Source ``period: 30m`` →
    ``30-MINUTE-LAST-EXTERNAL``.
    2026-08-18 review: Ichimoku conversion/base lines use low+high midpoints;
    short IMACD red requires ``ohlc4 <= mi`` not only ``ohlc4 < lo_smma``.

    Managed runtime (Strategy Refactor V3): the legacy balance x notional_fraction
    sizing maps to ``order_fraction`` of ``initial_capital`` x ``leverage`` through
    the shared ``capital_fraction_decision`` with the Runtime exposure snapshot.
    Reversals close reduce-only first and open only once flat with nothing pending.
    A ``stop_loss_pct`` stop from the actual average fill, checked on completed bars,
    latches a reduce-only exit until flat with no pending orders.
    """

    def __init__(self, config: ImacdIchimokuEmaTreeConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        cap = max(
            int(config.length_ma) + int(config.length_signal),
            int(config.leading_span_b_periods),
            int(config.displacement),
        ) + 8
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hi_smma: float | None = None
        self._lo_smma: float | None = None
        self._hi_seed: deque[float] = deque(maxlen=int(config.length_ma))
        self._lo_seed: deque[float] = deque(maxlen=int(config.length_ma))
        self._mi_ema1: float | None = None
        self._mi_ema2: float | None = None
        self._md_hist: deque[float] = deque(maxlen=int(config.length_signal) + 4)
        self._ema40 = ExponentialMovingAverage(int(config.ema_length))
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._cloud_a_hist: deque[float] = deque(maxlen=cap)
        self._cloud_b_hist: deque[float] = deque(maxlen=cap)
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None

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
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or stop_breached(
            side, self._average_entry(), bar.high.as_double(), bar.low.as_double(),
            float(self.config.stop_loss_pct),
        ):
            self._latch_risk_exit(side)
            return
        if side != 0:
            self._pending_reversal = 0
        if signals is None or self._has_pending():
            return
        target = 0
        if signals["long"] and side != 1:
            target = 1
        elif signals["short"] and side != -1:
            target = -1
        if target == 0:
            return
        if side != 0:
            # Close-then-open reversal: the new side is sized only once flat.
            self._pending_reversal = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._enter(OrderSide.BUY if target == 1 else OrderSide.SELL, close)

    def _latch_risk_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        """Open the pending reversal once the reduce-only close has flattened the account."""
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._enter(OrderSide.BUY if target == 1 else OrderSide.SELL, self._last_close)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ohlc4 = (open_ + high + low + close) / 4.0
        length_ma = int(self.config.length_ma)

        self._hi_smma = smma_next(self._hi_smma, high, length_ma, self._hi_seed)
        self._lo_smma = smma_next(self._lo_smma, low, length_ma, self._lo_seed)
        self._mi_ema1, self._mi_ema2, mi = zlema_next(
            self._mi_ema1,
            self._mi_ema2,
            ohlc4,
            length_ma,
        )
        if self._hi_smma is None or self._lo_smma is None:
            return None

        if mi > self._hi_smma:
            md = mi - self._hi_smma
        elif mi < self._lo_smma:
            md = mi - self._lo_smma
        else:
            md = 0.0
        self._md_hist.append(md)
        sig_len = int(self.config.length_signal)
        if len(self._md_hist) < sig_len:
            return None

        conv = int(self.config.conversion_periods)
        base = int(self.config.base_periods)
        span_b = int(self.config.leading_span_b_periods)
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < max(conv, base, span_b):
            return None
        lows = list(self._lows)
        highs = list(self._highs)
        conv_line = (min(lows[-conv:]) + max(highs[-conv:])) / 2.0
        base_line = (min(lows[-base:]) + max(highs[-base:])) / 2.0
        lead1 = (conv_line + base_line) / 2.0
        lead2 = (min(list(self._lows)[-span_b:]) + max(list(self._highs)[-span_b:])) / 2.0
        cloud_a = max(lead1, lead2)
        cloud_b = min(lead1, lead2)
        self._cloud_a_hist.append(cloud_a)
        self._cloud_b_hist.append(cloud_b)

        self._ema40.update_raw(close)
        if not self._ema40.initialized:
            return None

        if not trade:
            return {"long": False, "short": False}

        disp = int(self.config.displacement)
        lag = disp - 1
        if len(self._cloud_a_hist) <= lag:
            return {"long": False, "short": False}
        cloud_top = self._cloud_a_hist[-1 - lag]
        cloud_bottom = self._cloud_b_hist[-1 - lag]
        ema40 = float(self._ema40.value)

        bright_green = ohlc4 > mi and ohlc4 > self._hi_smma
        imacd_red = ohlc4 <= mi and ohlc4 < self._lo_smma
        return {
            "long": bright_green and ema40 > cloud_top,
            "short": imacd_red and ema40 < cloud_bottom,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
        self._hi_smma = None
        self._lo_smma = None
        self._hi_seed.clear()
        self._lo_seed.clear()
        self._mi_ema1 = None
        self._mi_ema2 = None
        self._md_hist.clear()
        self._ema40.reset()
        self._highs.clear()
        self._lows.clear()
        self._cloud_a_hist.clear()
        self._cloud_b_hist.clear()
