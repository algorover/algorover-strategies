from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import NonNegativeInt, PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-fast-rsi-body-filter-flip"


class _Rma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._sum = 0.0
        self._count = 0
        self.value = 0.0
        self.initialized = False

    def update(self, sample: float) -> None:
        if not self.initialized:
            self._sum += sample
            self._count += 1
            if self._count == self.period:
                self.value = self._sum / self.period
                self.initialized = True
            return
        self.value = (self.value * (self.period - 1) + sample) / self.period

    def reset(self) -> None:
        self.__init__(self.period)


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._up = _Rma(period)
        self._down = _Rma(period)
        self._prev: float | None = None
        self.value = 50.0
        self.initialized = False

    def update(self, close: float) -> None:
        if self._prev is None:
            self._prev = close
            return
        change = close - self._prev
        self._prev = close
        self._up.update(max(change, 0.0))
        self._down.update(max(-change, 0.0))
        if not (self._up.initialized and self._down.initialized):
            return
        self.initialized = True
        if self._down.value == 0.0:
            self.value = 100.0
        elif self._up.value == 0.0:
            self.value = 0.0
        else:
            self.value = 100.0 - (100.0 / (1.0 + self._up.value / self._down.value))

    def reset(self) -> None:
        self.__init__(self.period)


class DualFastRsiBodyFilterFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi1_period: PositiveInt = 7
    rsi1_limit: PositiveInt = 25
    use_rsi1: bool = True
    rsi2_period: PositiveInt = 14
    rsi2_limit: PositiveInt = 25
    use_rsi2: bool = True
    body_sma_period: PositiveInt = 10
    allow_long: bool = True
    allow_short: bool = True
    use_martingale: bool = False
    martingale_max_doublings: NonNegativeInt = 2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualFastRsiBodyFilterFlip(Strategy):
    """Dual fast RSI extremes with candle-body filter and same-bar flip.

    FMZ index 4589 — 快速RSI指标二次突破策略Double-Fast-RSI-Breakthrough-Strategy.md
    (Noro Fast RSI v2.0). Long on a red bar when RSI#1 or RSI#2 is below its
    limit, body exceeds SMA(body)/5, and the book is flat or close is below
    average; short is the green-bar mirror. Exit when the position-aligned bar
    color, both RSIs sit between their bands, and body exceeds SMA(body)/2.
    Pine ``if exit`` runs after entries and can flatten a same-bar flip.
    Martingale is present but defaults off. Source ``period: 15m`` →
    ``15-MINUTE-LAST-EXTERNAL``. Managed ``order_fraction`` 0.3 replaces percent-of-equity.
    Date-range inputs omitted (2018–2100 always true in the 90-day window).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders; it never opens while the opposite side is live. A same-bar exit signal
    cancels that deferred entry (the Pine exit flattens a same-bar flip). The optional
    martingale multiplier doubles after a losing exit-signal close, is capped at
    ``2 ** martingale_max_doublings``, and is passed to the shared decision as
    ``strategy_size_multiplier``; construction rejects
    ``order_fraction * 2 ** martingale_max_doublings > max_total_exposure_fraction`` when it is
    enabled. The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip, bounded
    martingale multiplier, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualFastRsiBodyFilterFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.use_martingale and (
            config.order_fraction * 2 ** int(config.martingale_max_doublings)
            > config.max_total_exposure_fraction
        ):
            raise ValueError(
                "order_fraction * 2 ** martingale_max_doublings exceeds exposure envelope",
            )
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not config.allow_long and not config.allow_short:
            raise ValueError("allow_long and allow_short cannot both be false")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi1 = _WilderRsi(int(config.rsi1_period))
        self._rsi2 = _WilderRsi(int(config.rsi2_period))
        self._body_window: deque[float] = deque(maxlen=int(config.body_sma_period))
        self._size_mult = 1.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        long_sig, short_sig, exit_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
            exit_sig = False

        side: OrderSide | None = None
        if not self._has_pending():
            if long_sig and self.config.allow_long and not is_long:
                side = OrderSide.BUY
            elif short_sig and self.config.allow_short and not is_short:
                side = OrderSide.SELL

        if exit_sig and in_position:
            # Pine ``if exit`` runs after entries and flattens a same-bar flip.
            if self.config.use_martingale:
                avg = self._avg_px()
                profitable = avg is not None and (
                    (is_long and close > avg) or (is_short and close < avg)
                )
                self._size_mult = 1.0 if profitable else min(
                    self._size_mult * 2.0, float(2 ** int(self.config.martingale_max_doublings)),
                )
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool]:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        self._rsi1.update(close)
        self._rsi2.update(close)
        body = abs(close - open_px)
        self._body_window.append(body)
        if not (
            self._rsi1.initialized
            and self._rsi2.initialized
            and len(self._body_window) >= int(self.config.body_sma_period)
        ):
            return False, False, False
        if not trade:
            return False, False, False
        abody = sum(self._body_window) / len(self._body_window)
        bar_dir = 1 if close > open_px else (-1 if close < open_px else 0)
        uplimit1 = 100.0 - float(self.config.rsi1_limit)
        dnlimit1 = float(self.config.rsi1_limit)
        uplimit2 = 100.0 - float(self.config.rsi2_limit)
        dnlimit2 = float(self.config.rsi2_limit)
        avg = self._avg_px()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        under_avg = avg is None or close < avg
        over_avg = avg is None or close > avg
        body_entry = body > abody / 5.0
        up1 = (
            bar_dir == -1
            and under_avg
            and self._rsi1.value < dnlimit1
            and body_entry
            and self.config.use_rsi1
        )
        dn1 = (
            bar_dir == 1
            and over_avg
            and self._rsi1.value > uplimit1
            and body_entry
            and self.config.use_rsi1
        )
        up2 = (
            bar_dir == -1
            and under_avg
            and self._rsi2.value < dnlimit2
            and body_entry
            and self.config.use_rsi2
        )
        dn2 = (
            bar_dir == 1
            and over_avg
            and self._rsi2.value > uplimit2
            and body_entry
            and self.config.use_rsi2
        )
        norma = (
            dnlimit1 < self._rsi1.value < uplimit1 and dnlimit2 < self._rsi2.value < uplimit2
        )
        exit_sig = (
            ((is_long and bar_dir == 1 and norma) or (is_short and bar_dir == -1 and norma))
            and body > abody / 2.0
        )
        return up1 or up2, dn1 or dn2, exit_sig

    def _avg_px(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price, self._size_mult)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float, size_multiplier: float = 1.0):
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
                strategy_size_multiplier=size_multiplier,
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
                     "strategy_size_multiplier": size_multiplier,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi1.reset()
        self._rsi2.reset()
        self._body_window.clear()
        self._size_mult = 1.0
        self._exit_pending = False
        self._deferred_entry = None
