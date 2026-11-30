from __future__ import annotations

import math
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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _FramaLine:
    """Single Pine ``ma()`` FRAMA series from FMZ 3551."""

    def __init__(self, length: int, fc: int, sc: int) -> None:
        self.length = length
        self.fc = fc
        self.sc = sc
        self.len1 = length // 2
        self._warmup = length + self.len1
        self._highs: deque[float] = deque(maxlen=self._warmup)
        self._lows: deque[float] = deque(maxlen=self._warmup)
        self._out: float | None = None
        self._prev_dimen: float | None = None
        self._w = math.log(2.0 / (sc + 1.0))

    def update(self, src: float, high: float, low: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._warmup:
            return None

        highs = list(self._highs)
        lows = list(self._lows)
        flen = self.length
        len1 = self.len1
        h1 = max(highs[-len1:])
        l1 = min(lows[-len1:])
        n1 = (h1 - l1) / len1
        h2 = max(highs[-(flen + len1):-len1])
        l2 = min(lows[-(flen + len1):-len1])
        n2 = (h2 - l2) / len1
        h3 = max(highs)
        l3 = min(lows)
        n3 = (h3 - l3) / flen

        if n1 > 0.0 and n2 > 0.0 and n3 > 0.0:
            dimen = (math.log(n1 + n2) - math.log(n3)) / math.log(2.0)
        else:
            dimen = self._prev_dimen if self._prev_dimen is not None else 0.0
        self._prev_dimen = dimen

        alpha1 = math.exp(self._w * (dimen - 1.0))
        old_alpha = min(1.0, max(0.01, alpha1))
        old_n = (2.0 - old_alpha) / old_alpha
        n_val = ((self.sc - self.fc) * (old_n - 1.0)) / (self.sc - 1.0) + self.fc
        alpha_raw = 2.0 / (n_val + 1.0)
        alpha = min(1.0, max(2.0 / (self.sc + 1.0), alpha_raw))

        if self._out is None:
            self._out = src
        else:
            self._out = (1.0 - alpha) * self._out + alpha * src
        return self._out

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._out = None
        self._prev_dimen = None


STRATEGY_SLUG = "frama-dual-line-cross-flip"


class FramaDualLineCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    frama_length: PositiveInt = 12
    frama_fc: PositiveInt = 1
    frama_sc: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 400


class FramaDualLineCrossFlip(Strategy):
    """Nested weekly FRAMA crossover long/short flip.

    FMZ index 3551 — Trend-Following-Strategy-with-Moving-Averages-and-SuperTrend.md.
    Executable Pine with ``enterRule``/``exitRule`` default false: ``crossover(frama, signal)``
    long and ``crossunder`` short only; SuperTrend plots are not wired to entries.
    FRAMA computed on ``request.security(..., 1W, ...)`` OHLC → ``1-WEEK-LAST-EXTERNAL``.

    Changelog 2026-08-14 review: flip flatten before ``_has_pending()``; only new
    entries are pending-gated.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (replacing
    the legacy ``notional_fraction``). A flip closes reduce-only first and opens
    the new side only once flat with no working orders. The source has no price
    stop, so a ``stop_loss_pct`` stop from the actual average fill is checked on
    completed bars; it cancels orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: FramaDualLineCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        flen = int(config.frama_length)
        fc = int(config.frama_fc)
        sc = int(config.frama_sc)
        self._frama = _FramaLine(flen, fc, sc)
        self._signal = _FramaLine(flen, fc, sc)
        self._prev_frama: float | None = None
        self._prev_signal: float | None = None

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
        # A flip that could not open before the next bar is stale; the new bar decides.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        loss_stop = (is_long or is_short) and self._loss_stop_hit(
            long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
        )
        if self._exit_pending or loss_stop:
            self._run_exit_latch(is_long, is_short)
            return
        if signals is None:
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and is_short:
            self._reverse(OrderSide.BUY, close)
            return
        if short_sig and is_long:
            self._reverse(OrderSide.SELL, close)
            return
        if self._has_pending():
            return
        if long_sig and not is_long:
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_frama = self._prev_frama
        prev_signal = self._prev_signal

        frama = self._frama.update(close, high, low)
        if frama is None:
            return None
        signal = self._signal.update(frama, high, low)
        if signal is None or prev_frama is None or prev_signal is None:
            self._prev_frama = frama
            self._prev_signal = signal
            return None

        long_sig = short_sig = False
        if trade:
            long_sig = crossed_over(prev_frama, prev_signal, frama, signal)
            short_sig = crossed_under(prev_frama, prev_signal, frama, signal)
        self._prev_frama = frama
        self._prev_signal = signal
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    def _loss_stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill; fails closed without a fill price."""
        average = self._average_fill()
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._frama.reset()
        self._signal.reset()
        self._prev_frama = None
        self._prev_signal = None
        self._pending_reversal = None
        self._exit_pending = False
