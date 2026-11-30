from __future__ import annotations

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


STRATEGY_SLUG = "vol-stop-transition-flip"


class WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class VolatilityStop:
    def __init__(self, length: int, multiplier: float) -> None:
        self.multiplier = multiplier
        self.atr = WilderAtr(length)
        self.value: float | None = None
        self.is_uptrend: bool | None = None
        self._maximum: float | None = None
        self._minimum: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None and self.is_uptrend is not None

    def update(self, *, high: float, low: float, close: float) -> None:
        maximum = max(self._maximum if self._maximum is not None else close, close)
        minimum = min(self._minimum if self._minimum is not None else close, close)
        self.atr.update(high, low, close)
        if self.atr.value is None:
            self._maximum = maximum
            self._minimum = minimum
            return

        previous_uptrend = self.is_uptrend if self.is_uptrend is not None else True
        stop = (
            maximum - self.multiplier * self.atr.value
            if previous_uptrend
            else minimum + self.multiplier * self.atr.value
        )
        previous_stop = self.value if self.value is not None else stop
        candidate = max(previous_stop, stop) if previous_uptrend else min(previous_stop, stop)
        is_uptrend = close - candidate >= 0.0
        trend_changed = self.is_uptrend is not None and is_uptrend != previous_uptrend

        self._maximum = close if trend_changed else maximum
        self._minimum = close if trend_changed else minimum
        if trend_changed:
            self.value = (
                self._maximum - self.multiplier * self.atr.value
                if is_uptrend
                else self._minimum + self.multiplier * self.atr.value
            )
        else:
            self.value = candidate
        self.is_uptrend = is_uptrend

    def reset(self) -> None:
        self.atr.reset()
        self.value = None
        self.is_uptrend = None
        self._maximum = None
        self._minimum = None


class VolStopTransitionFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    multiplier: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class VolStopTransitionFlip(Strategy):
    """Flip long/short on volatility-stop trend transitions with stop exits.

    FMZ index 3485 (Dynamic-Timing-and-Position-Management-Strategy-Based-on-Volatility.md).
    Executable Pine: enter long on ``uptrend and not uptrend[1]``, short on downtrend
    transition; exit long when ``low < vStop``, exit short when ``high > vStop``.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL`` (title mentions 5m; code header
    wins). Pine risk-based ``position_size`` replaced by ``notional_fraction``; session
    ``close_all`` at 15:15 omitted for 24/7 crypto perps.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the ``notional_fraction``
    0.3 maps to ``leverage x order_fraction``). The source volatility-stop exit is the loss
    exit; its state is rebuilt from the warmup history (restart-safe) and a hit cancels
    orders and latches reduce-only closes until flat with nothing pending. As in the
    source, the close order pending on a transition bar blocks a same-bar entry.
    """

    def __init__(self, config: VolStopTransitionFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.multiplier < 0.01:
            raise ValueError("multiplier must be >= 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._vol_stop = VolatilityStop(int(config.length), float(config.multiplier))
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
        state = self._advance(bar, trade=True)
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = state is not None and (
            (is_long and bar.low.as_double() < state["vstop"])
            or (is_short and bar.high.as_double() > state["vstop"])
        )
        if self._exit_pending or stop_hit:
            # The source's pending close order also blocked a same-bar entry.
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return

        close = bar.close.as_double()
        side = None
        if state["long_transition"] and not is_long:
            side = OrderSide.BUY
        elif state["short_transition"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close reduce-only; as in the source the pending close blocks a same-bar entry.
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        close = bar.close.as_double()
        prev_uptrend = self._vol_stop.is_uptrend
        self._vol_stop.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
        )
        if not self._vol_stop.initialized or self._vol_stop.value is None:
            return None

        uptrend = bool(self._vol_stop.is_uptrend)
        long_transition = False
        short_transition = False
        if trade and prev_uptrend is not None:
            long_transition = uptrend and not prev_uptrend
            short_transition = not uptrend and prev_uptrend

        if not trade:
            return None
        return {
            "vstop": float(self._vol_stop.value),
            "long_transition": long_transition,
            "short_transition": short_transition,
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

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._vol_stop.reset()
        self._exit_pending = False
