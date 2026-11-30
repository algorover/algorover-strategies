from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vwma-rsi-atr-long"


class _VolumeWeightedMa:
    def __init__(self, period: int) -> None:
        self.period = period
        self._pv: deque[float] = deque(maxlen=period)
        self._vol: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, price: float, volume: float) -> None:
        self._pv.append(price * volume)
        self._vol.append(volume)
        if len(self._pv) == self.period:
            total_vol = sum(self._vol)
            self.value = sum(self._pv) / total_vol if total_vol > 0.0 else price

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._pv.clear()
        self._vol.clear()
        self.value = None


class VwmaRsiAtrLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vwma_length: PositiveInt = 33
    atr_period: PositiveInt = 33
    atr_multiplier: PositiveFloat = 3.5
    rsi_of_vwma_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36

class VwmaRsiAtrLong(Strategy):
    """Long-only VWMA trend with RSI-of-VWMA filter and ATR trailing stop.

    Pine uses ``rsi(vwma(close, n), m)`` (Wilder), bullish bar filter, and the
    Chandelier-style ``xATRTrailingStop`` state machine. Exits on
    ``crossunder(close, xATRTrailingStop)``. Only long entries exist in the source.

    Managed runtime contract: the long entry goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); the legacy equity-based
    ``notional_fraction`` maps to ``leverage × order_fraction`` of ``initial_capital``.
    The ATR trail is re-anchored every bar, so a ``stop_loss_pct`` stop from the actual
    average fill (``avg_px_open``) is checked on completed bars. Both exits cancel open
    orders and close reduce-only, latched until flat with nothing pending.

    Known port issue kept unchanged (owner decision): the RSI filter compares the
    Nautilus 0–1 RSI value with the Pine 0–100 level 30, so the default entry filter
    never passes.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, percent loss exit from
    avg_px_open and exit latch.
    """

    def __init__(self, config: VwmaRsiAtrLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._vwma = _VolumeWeightedMa(int(config.vwma_length))
        self._rsi = RelativeStrengthIndex(config.rsi_of_vwma_length, ma_type=MovingAverageType.WILDER)
        self.atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)
        self._trail: float | None = None
        self._pos = 0
        self._prev_close: float | None = None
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        entry, exit_long, _ = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=not is_short,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if exit_long and is_long:
            self._latch_exit(True)
            return
        if entry and not is_long:
            self._open(OrderSide.BUY, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool, float | None]:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._vwma.update(close, volume)
        self.atr.update_raw(high, low, close)
        if self._vwma.initialized:
            self._rsi.update_raw(self._vwma.value)
        if not self._vwma.initialized or not self.atr.initialized or not self._rsi.initialized:
            self._prev_close = close
            return False, False, None

        n_loss = float(self.config.atr_multiplier) * self.atr.value
        prior_trail = 0.0 if self._trail is None else self._trail
        prior_close = close if self._prev_close is None else self._prev_close

        if close > prior_trail and prior_close > prior_trail:
            trail = max(prior_trail, close - n_loss)
        elif close < prior_trail and prior_close < prior_trail:
            trail = min(prior_trail, close + n_loss)
        elif close > prior_trail:
            trail = close - n_loss
        else:
            trail = close + n_loss
        self._trail = trail

        prior_pos = self._pos
        if prior_close < prior_trail and close > prior_trail:
            self._pos = 1
        elif prior_close > prior_trail and close < prior_trail:
            self._pos = -1

        exit_long = prior_close >= prior_trail and close < trail
        entry = (
            self._rsi.value >= 30.0
            and close > open_
            and close > self._vwma.value
            and self._pos == 1
        )
        self._prev_close = close
        _ = prior_pos
        return entry, exit_long, trail

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> bool:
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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
        self._vwma.reset()
        self._rsi.reset()
        self.atr.reset()
        self._trail = self._prev_close = None
        self._pos = 0
        self._exit_pending = False
