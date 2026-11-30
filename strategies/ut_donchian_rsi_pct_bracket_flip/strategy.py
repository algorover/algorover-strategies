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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ut-donchian-rsi-pct-bracket-flip"


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


class _AtrTrail:
    def __init__(self, atr_period: int, key: float) -> None:
        self._atr = _WilderRma(atr_period)
        self._key = key
        self.value: float | None = None
        self._prev_src: float | None = None
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float, src: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        atr_val = self._atr.update(tr)
        self._prev_close = close
        if atr_val is None:
            self._prev_src = src
            return
        n_loss = self._key * atr_val
        prior = 0.0 if self.value is None else self.value
        prior_src = src if self._prev_src is None else self._prev_src
        if src > prior and prior_src > prior:
            self.value = max(prior, src - n_loss)
        elif src < prior and prior_src < prior:
            self.value = min(prior, src + n_loss)
        elif src > prior:
            self.value = src - n_loss
        else:
            self.value = src + n_loss
        self._prev_src = src

    @property
    def initialized(self) -> bool:
        return self.value is not None


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class UtDonchianRsiPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_key: PositiveFloat = 1.0
    atr_period: PositiveInt = 10
    exit_pct: PositiveFloat = 0.002
    rsi_period: PositiveInt = 14
    rsi_midline: PositiveFloat = 50.0
    donchian_length: PositiveInt = 20
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class UtDonchianRsiPctBracketFlip(Strategy):
    """UT Bot ATR trail cross with Donchian basis and RSI percent bracket flip.

    FMZ index 3978 (Multi-Indicator-Adaptive-Trend-Following-Strategy.md). Long when price
    crosses above ATR trailing stop with RSI>50 and price above Donchian mid; short mirror.
    Exit at ±0.2% from entry. Heikin Ashi optional input omitted (close source). Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source ``exit_pct`` bracket is kept: its stop leg is the loss
    exit (cancel open orders, reduce-only close, latched until flat, no entry that bar);
    its target leg closes reduce-only and a same-bar signal opens only after the close
    is confirmed flat. Brackets missing after a restart are rebuilt from the actual
    average fill (``avg_px_open``); a position without a strategy record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart-safe bracket rebuild and exit latch.
    """

    def __init__(self, config: UtDonchianRsiPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.exit_pct < 1.0:
            raise ValueError("exit_pct must be a fraction of at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._trail = _AtrTrail(int(config.atr_period), float(config.atr_key))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        dc_len = int(config.donchian_length)
        self._highs: deque[float] = deque(maxlen=dc_len)
        self._lows: deque[float] = deque(maxlen=dc_len)
        self._prev_src: float | None = None
        self._prev_trail: float | None = None
        self._profit_target = 0.0
        self._stop_price = 0.0
        self._side: OrderSide | None = None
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
        signals = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        src = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position:
            hit = self._bracket_hit(src, is_long=is_long)
            if hit == "stop":
                self._clear_brackets()
                self._latch_exit(True)
                return
            if hit == "target":
                self._clear_brackets()
                self.close_all_positions(trade_id, reduce_only=True)
                if signals is not None and (signals[0] or signals[1]):
                    side = OrderSide.BUY if signals[0] else OrderSide.SELL
                    # Open only after the target close is confirmed flat.
                    self._deferred_entry = (side, src)
                return
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            entry = (OrderSide.BUY, src)
        elif short_sig and not is_short:
            entry = (OrderSide.SELL, src)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._clear_brackets()
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(*entry)

    def _bracket_hit(self, src: float, *, is_long: bool) -> str | None:
        """Return ``"stop"``, ``"target"`` or ``None``; rebuild missing brackets from the fill."""
        side = OrderSide.BUY if is_long else OrderSide.SELL
        if self._side != side or self._stop_price <= 0.0:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not positions or float(positions[0].avg_px_open) <= 0.0:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return "stop"
            self._arm(side, float(positions[0].avg_px_open))
        if is_long:
            if src <= self._stop_price:
                return "stop"
            return "target" if src >= self._profit_target else None
        if src >= self._stop_price:
            return "stop"
        return "target" if src <= self._profit_target else None

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        src = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = src
        prev_src = self._prev_src
        prev_trail = self._prev_trail
        self._rsi.update_raw(src)
        self._highs.append(high)
        self._lows.append(low)
        self._trail.update(high, low, close, src)
        if not (
            self._rsi.initialized
            and self._trail.initialized
            and len(self._highs) == self._highs.maxlen
            and len(self._lows) == self._lows.maxlen
            and prev_src is not None
            and prev_trail is not None
        ):
            self._prev_src = src
            if self._trail.value is not None:
                self._prev_trail = self._trail.value
            return None
        trail = self._trail.value
        basis = (max(self._highs) + min(self._lows)) / 2.0
        rsi_val = float(self._rsi.value) * 100.0
        above = crossed_over(prev_src, prev_trail, src, trail)
        below = crossed_over(prev_trail, prev_src, trail, src)
        mid = float(self.config.rsi_midline)
        long_sig = src > trail and above and rsi_val > mid and src > basis
        short_sig = src < trail and below and rsi_val < mid and src < basis
        self._prev_src = src
        self._prev_trail = trail
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._arm(side, price)

    def _arm(self, side: OrderSide, price: float) -> None:
        pct = float(self.config.exit_pct)
        if side == OrderSide.BUY:
            self._profit_target = price * (1.0 + pct)
            self._stop_price = price * (1.0 - pct)
        else:
            self._profit_target = price * (1.0 - pct)
            self._stop_price = price * (1.0 + pct)
        self._side = side

    def _clear_brackets(self) -> None:
        self._profit_target = 0.0
        self._stop_price = 0.0
        self._side = None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._deferred_entry = None
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
