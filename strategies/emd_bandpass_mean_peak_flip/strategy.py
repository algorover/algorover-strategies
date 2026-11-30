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
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "emd-bandpass-mean-peak-flip"


class EmdBandpassMeanPeakFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    delta: float = 0.5
    fraction: PositiveFloat = 0.1
    peak_avg_length: PositiveInt = 50
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmdBandpassMeanPeakFlip(Strategy):
    """EMD bandpass mean vs scaled peak/valley sticky long/short flip.

    FMZ index 3589 (Empirical-Mode-Decomposition-Based-Quantitative-Trading-Strategy.md).
    Pine bandpass on ``hl2``, ``sma(bpf, 2*Length)`` mean versus ``Fraction`` times
    rolling peak/valley averages; sticky ``pos`` with ``strategy.entry`` both sides.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-17: initial port; bar-close entries replace tick timing.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The
    source has no loss exit, so an added ``stop_loss_pct`` stop from the
    actual average fill cancels orders and latches reduce-only closes until
    actually flat with no working orders; the sticky stance may then re-enter
    on a later bar. A flip closes reduce-only first and opens
    only once flat with no working orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, fill-based
    percent stop, exit latch and close-then-open flips.
    """

    def __init__(self, config: EmdBandpassMeanPeakFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None
        length = int(config.length)
        beta = math.cos(math.pi * (360.0 / length) / 180.0)
        gamma = 1.0 / math.cos(math.pi * (720.0 * float(config.delta) / length) / 180.0)
        self._alpha = gamma - math.sqrt(gamma * gamma - 1.0)
        self._beta = beta
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hl2_prev1 = 0.0
        self._hl2_prev2 = 0.0
        self._bpf_prev1 = 0.0
        self._bpf_prev2 = 0.0
        self._bpf_values: deque[float] = deque(maxlen=2 * length + 2)
        self._peak_values: deque[float] = deque(maxlen=int(config.peak_avg_length) + 2)
        self._valley_values: deque[float] = deque(maxlen=int(config.peak_avg_length) + 2)
        self._peak_carry = 0.0
        self._valley_carry = 0.0
        self._pos = 0
        self._bars_seen = 0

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
        # A flip that could not open before this bar is stale; the new bar decides.
        self._pending_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and not self._exit_pending and self._stop_hit(
            long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
        ):
            self._exit_pending = True
        possig = self._advance(bar, trade=True)
        if self._exit_pending:
            self._run_exit_latch()
            return
        if possig is None or self._has_pending():
            return
        self._apply_signal(possig, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        bpf = (
            0.5 * (1.0 - self._alpha) * (hl2 - self._hl2_prev2)
            + self._beta * (1.0 + self._alpha) * self._bpf_prev1
            - self._alpha * self._bpf_prev2
        )
        self._bars_seen += 1
        if self._bars_seen >= 3:
            if self._bpf_prev1 > bpf and self._bpf_prev1 > self._bpf_prev2:
                self._peak_carry = self._bpf_prev1
            if self._bpf_prev1 < bpf and self._bpf_prev1 < self._bpf_prev2:
                self._valley_carry = self._bpf_prev1

        self._bpf_prev2 = self._bpf_prev1
        self._bpf_prev1 = bpf
        self._hl2_prev2 = self._hl2_prev1
        self._hl2_prev1 = hl2
        self._bpf_values.append(bpf)
        self._peak_values.append(self._peak_carry)
        self._valley_values.append(self._valley_carry)

        mean_len = 2 * int(self.config.length)
        avg_len = int(self.config.peak_avg_length)
        if len(self._bpf_values) < mean_len or len(self._peak_values) < avg_len:
            return None

        window_bpf = list(self._bpf_values)[-mean_len:]
        window_peak = list(self._peak_values)[-avg_len:]
        window_valley = list(self._valley_values)[-avg_len:]
        x_mean = sum(window_bpf) / mean_len
        x_avr_peak = sum(window_peak) / avg_len
        x_avr_valley = sum(window_valley) / avg_len
        n_avr_peak = float(self.config.fraction) * x_avr_peak
        n_avr_valley = float(self.config.fraction) * x_avr_valley

        if x_mean > n_avr_peak and x_mean > n_avr_valley:
            self._pos = 1
        elif x_mean < n_avr_peak and x_mean < n_avr_valley:
            self._pos = -1

        if not trade:
            return None

        possig = self._pos
        if self.config.trade_reverse:
            if possig == 1:
                return -1
            if possig == -1:
                return 1
        return possig

    def _apply_signal(self, possig: int, close: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if possig == 1 and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif possig == -1 and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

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

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        # No strategy position record or fill price (e.g. after restart): exit, never hold blind.
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self._pending_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        """Open a deferred reversal only once flat with no working orders."""
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_entry = None
        side, price = pending
        self._enter(side, price)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hl2_prev1 = 0.0
        self._hl2_prev2 = 0.0
        self._bpf_prev1 = 0.0
        self._bpf_prev2 = 0.0
        self._bpf_values.clear()
        self._peak_values.clear()
        self._valley_values.clear()
        self._peak_carry = 0.0
        self._valley_carry = 0.0
        self._pos = 0
        self._bars_seen = 0
        self._exit_pending = False
        self._pending_entry = None
