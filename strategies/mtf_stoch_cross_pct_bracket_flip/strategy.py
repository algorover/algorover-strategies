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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-stoch-cross-pct-bracket-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Stochastic:
    def __init__(self, length: int, smooth_k: int, smooth_d: int) -> None:
        self._length = length
        self._smooth_k = smooth_k
        self._smooth_d = smooth_d
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._closes: deque[float] = deque(maxlen=length)
        self._raw_k: deque[float] = deque(maxlen=smooth_k)
        self._k_vals: deque[float] = deque(maxlen=smooth_d)
        self.k = 0.0
        self.d = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._closes) < self._length:
            return
        highest = max(self._highs)
        lowest = min(self._lows)
        raw = 100.0 * (close - lowest) / (highest - lowest) if highest != lowest else 50.0
        self._raw_k.append(raw)
        if len(self._raw_k) < self._smooth_k:
            return
        self.k = sum(self._raw_k) / self._smooth_k
        self._k_vals.append(self.k)
        if len(self._k_vals) < self._smooth_d:
            return
        self.d = sum(self._k_vals) / self._smooth_d
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_k.clear()
        self._k_vals.clear()
        self.k = self.d = 0.0
        self._initialized = False


class MtfStochCrossPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "30-MINUTE-LAST-EXTERNAL"
    stoch_length: PositiveInt = 14
    stoch_smooth_k: PositiveInt = 3
    stoch_smooth_d: PositiveInt = 3
    oversold: PositiveFloat = 20.0
    overbought: PositiveFloat = 80.0
    take_profit_pct: PositiveFloat = 1.7
    stop_loss_pct: PositiveFloat = 1.7
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfStochCrossPctBracketFlip(Strategy):
    """Daily Stochastic cross with 30m HTF confirm and percent brackets.

    FMZ index 4104. Pine ``period: 1d`` with ``tfHigher=30`` (30-minute HTF).
    Long on K/D cross up with K<20 and HTF K<20 & K>D; short symmetric above 80.
    ``strategy.exit`` brackets at entry ± ``takeProfit``/``stopLoss`` percent.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). A signal while in a position (either side,
    as in the source) closes reduce-only first and opens only in ``on_position_closed``
    once flat with nothing pending; brackets are set only for a submitted entry. After a
    restart without bracket state they are rebuilt from the actual average entry; a net
    position without a strategy position record is closed. Bracket exits latch until flat
    with nothing pending.
    """

    def __init__(self, config: MtfStochCrossPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.take_profit_pct >= 100.0:
            raise ValueError("take_profit_pct must be below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._stoch = _Stochastic(
            int(config.stoch_length),
            int(config.stoch_smooth_k),
            int(config.stoch_smooth_d),
        )
        self._htf_stoch = _Stochastic(
            int(config.stoch_length),
            int(config.stoch_smooth_k),
            int(config.stoch_smooth_d),
        )
        self._prev_k: float | None = None
        self._prev_d: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return

        close = bar.close.as_double()
        side = OrderSide.BUY if long_sig else OrderSide.SELL
        if in_position:
            # Source closes any open position (same or opposite side) and re-enters.
            self._flip(side, close)
        else:
            self._open(side, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart without bracket state: rebuild the percent brackets from the actual entry.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._arm_brackets(OrderSide.BUY if is_long else OrderSide.SELL, entry)
        return self._bracket_hit(high=high, low=low, is_long=is_long)

    def _open(self, side: OrderSide, close: float) -> None:
        if self._enter(side, close):
            self._arm_brackets(side, close)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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

    def _advance_htf(self, bar: Bar) -> None:
        self._htf_stoch.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_k, prev_d = self._stoch.k, self._stoch.d
        self._stoch.update(high, low, close)
        long_sig = short_sig = False
        if (
            trade
            and self._stoch.initialized
            and self._htf_stoch.initialized
            and prev_k is not None
            and prev_d is not None
        ):
            k = self._stoch.k
            d = self._stoch.d
            hk = self._htf_stoch.k
            hd = self._htf_stoch.d
            os_ = float(self.config.oversold)
            ob = float(self.config.overbought)
            long_sig = (
                _crossed_over(prev_k, prev_d, k, d)
                and k < os_
                and hk < os_
                and hk > hd
            )
            short_sig = (
                _crossed_under(prev_k, prev_d, k, d)
                and k > ob
                and hk > ob
                and hk < hd
            )
        if self._stoch.initialized:
            self._prev_k = self._stoch.k
            self._prev_d = self._stoch.d
        return long_sig, short_sig

    def _arm_brackets(self, side: OrderSide, close: float) -> None:
        tp_pct = float(self.config.take_profit_pct) / 100.0
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        if side == OrderSide.BUY:
            self._stop_price = close * (1.0 - sl_pct)
            self._take_profit_price = close * (1.0 + tp_pct)
        else:
            self._stop_price = close * (1.0 + sl_pct)
            self._take_profit_price = close * (1.0 - tp_pct)

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in {self.signal_bar_type, self.htf_bar_type}:
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._stoch.reset()
        self._htf_stoch.reset()
        self._prev_k = None
        self._prev_d = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
