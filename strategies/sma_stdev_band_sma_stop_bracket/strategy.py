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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _SmaStdevBands:
    """Pine ``ta.sma`` + ``ta.stdev`` bands."""

    def __init__(self, length: int, multiplier: float) -> None:
        self.length = length
        self.multiplier = multiplier
        self._values: deque[float] = deque(maxlen=length)
        self.sma: float | None = None
        self.upper: float | None = None
        self.lower: float | None = None

    def update(self, close: float) -> None:
        self._values.append(close)
        if len(self._values) < self.length:
            self.sma = self.upper = self.lower = None
            return
        vals = list(self._values)
        mean = sum(vals) / self.length
        variance = sum((value - mean) ** 2 for value in vals) / self.length
        stdev = variance**0.5
        self.sma = mean
        self.upper = mean + stdev * self.multiplier
        self.lower = mean - stdev * self.multiplier

    @property
    def initialized(self) -> bool:
        return self.sma is not None

    def reset(self) -> None:
        self._values.clear()
        self.sma = self.upper = self.lower = None


STRATEGY_SLUG = "sma-stdev-band-sma-stop-bracket"


class SmaStdevBandSmaStopBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 50
    deviation_multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 12.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class SmaStdevBandSmaStopBracket(Strategy):
    """SMA stdev band breakout with SMA-refreshed percent stop.

    FMZ index 3231 (Average-Line-Breakthrough-Strategy.md). Long on
    ``crossover(close, lowerBand)``, short on ``crossunder(close, upperBand)``;
    stop levels refresh when price crosses the SMA. Source ``period: 1d``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the preset
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source SMA-refreshed close stop can be unset or stale and is lost on restart, so
    V3 also applies ``stop_loss_pct`` from the actual average fill on completed bars;
    either stop latches (cancel orders, keep closing reduce-only) until flat with
    nothing pending. A band cross against an open position closes reduce-only first and
    opens the new side only in ``on_position_closed`` once flat with nothing pending.
    """

    def __init__(self, config: SmaStdevBandSmaStopBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be between 0.1 and 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._bands = _SmaStdevBands(int(config.ma_length), float(config.deviation_multiplier))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_sma: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None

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
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        signals = self._advance(bar, trade=True)
        if signals is None:
            return None
        buy, sell, sma_cross_up, sma_cross_down = signals
        close = bar.close.as_double()
        # Source: stop levels refresh from the close whenever price crosses the SMA.
        if sma_cross_up:
            self._long_stop = close * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        if sma_cross_down:
            self._short_stop = close * (1.0 + float(self.config.stop_loss_pct) / 100.0)
        return {"long": buy, "short": sell, "exit_long": False, "exit_short": False}

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._bands.update(close)
        if not self._bands.initialized:
            return None

        upper = self._bands.upper
        lower = self._bands.lower
        sma = self._bands.sma
        assert upper is not None and lower is not None and sma is not None

        buy = sell = sma_cross_up = sma_cross_down = False
        if self._prev_close is not None and self._prev_lower is not None:
            buy = crossed_over(self._prev_close, self._prev_lower, close, lower)
        if self._prev_close is not None and self._prev_upper is not None:
            sell = crossed_under(self._prev_close, self._prev_upper, close, upper)
        if self._prev_close is not None and self._prev_sma is not None:
            sma_cross_up = crossed_over(self._prev_close, self._prev_sma, close, sma)
            sma_cross_down = crossed_under(self._prev_close, self._prev_sma, close, sma)

        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        self._prev_sma = sma
        if not trade:
            return None
        return buy, sell, sma_cross_up, sma_cross_down

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source SMA-refreshed close stop plus the V3 percent stop from the actual average fill."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        close = bar.close.as_double()
        if is_long:
            if bar.low.as_double() * 100.0 <= entry * (100.0 - sl):
                return True
            return self._long_stop is not None and close <= self._long_stop
        if bar.high.as_double() * 100.0 >= entry * (100.0 + sl):
            return True
        return self._short_stop is not None and close >= self._short_stop

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        # Source clears the closed side's SMA stop when that side exits.
        if getattr(event, "entry", None) == OrderSide.SELL:
            self._short_stop = None
        else:
            self._long_stop = None
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bands.reset()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._prev_sma = None
        self._long_stop = None
        self._short_stop = None
        self._exit_pending = False
        self._deferred_entry = None
