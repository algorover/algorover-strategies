from __future__ import annotations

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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-di-plus-minus-atr-trail-long"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _PineDi:
    """Pine ``get_ADX`` plus/minus DM from FMZ index 4090."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._smooth_tr = 0.0
        self._smooth_plus = 0.0
        self._smooth_minus = 0.0
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.plus_dm = 0.0
        self.minus_dm = 0.0
        self._ready = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        up = high - self._prev_high
        down = self._prev_low - low
        plus = up if up > down and up > 0.0 else 0.0
        minus = down if down > up and down > 0.0 else 0.0
        length = self._length
        self._smooth_tr = self._smooth_tr - self._smooth_tr / length + tr
        self._smooth_plus = self._smooth_plus - self._smooth_plus / length + plus
        self._smooth_minus = self._smooth_minus - self._smooth_minus / length + minus
        if self._smooth_tr == 0.0:
            self.plus_dm = self.minus_dm = 0.0
        else:
            self.plus_dm = self._smooth_plus / self._smooth_tr * 100.0
            self.minus_dm = self._smooth_minus / self._smooth_tr * 100.0
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        self._ready = True

    @property
    def initialized(self) -> bool:
        return self._ready

    def reset(self) -> None:
        self.__init__(self._length)


class MtfDiPlusMinusAtrTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    adx_length: PositiveInt = 14
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class MtfDiPlusMinusAtrTrailLong(Strategy):
    """Dual-timeframe DI+>DI- long with ATR trailing stop on chart lows.

    FMZ index 4090 (Dual-Timeframe-DI-Trend-Following-Strategy.md). Pine chart TF
    ``basePeriod: 1h`` with ``tf2=1D``; enter long when both frames have DI+ above DI-;
    trail stop at ``max(prior_stop, low - atr*2)``. Long-only — Pine has no short branch.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A trailing-stop hit cancels
    open orders and closes reduce-only, latching until actually flat with nothing
    pending. After a restart the trailing stop is rebuilt from ``avg_px_open`` minus the
    current ATR multiple and then ratchets as in the source; if it cannot be rebuilt,
    the net position has no strategy record, or the position is short, it is closed
    through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, trailing-stop restore and
    exit latch.
    """

    def __init__(self, config: MtfDiPlusMinusAtrTrailLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_stop_mult < 0.01:
            raise ValueError("atr_stop_mult must be at least 0.01")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        length = int(config.adx_length)
        self._di_ltf = _PineDi(length)
        self._di_htf = _PineDi(length)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._stop_price = 0.0
        self._tracking = False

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

        entry = self._advance(bar, trade=True)
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if is_long and not self._tracking:
            # Restart: rebuild the ATR trailing stop from the actual average fill.
            self._restore_stop()
        # Long-only: an unexpected short is closed rather than held.
        risk_exit = is_short or (is_long and self._risk_exit(low))
        if self._exit_pending or risk_exit:
            self._tracking = False
            self._stop_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = False
        if entry is None:
            return

        if entry and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, bar.close.as_double())
            is_long = True

        if is_long and self._atr.initialized:
            buffer = float(self._atr.value) * float(self.config.atr_stop_mult)
            candidate = low - buffer
            self._stop_price = max(self._stop_price, candidate) if self._tracking else candidate
            self._tracking = True
        elif not is_long:
            self._tracking = False
            self._stop_price = 0.0

    def _restore_stop(self) -> None:
        entry = self._strategy_entry()
        if entry is None or not self._atr.initialized:
            return
        self._stop_price = entry - float(self._atr.value) * float(self.config.atr_stop_mult)
        self._tracking = True

    def _risk_exit(self, low: float) -> bool:
        if self._strategy_entry() is None or not self._tracking:
            # Missing strategy record or stop that cannot be rebuilt: exit, never hold unprotected.
            return True
        return low <= self._stop_price

    def _advance_htf(self, bar: Bar) -> None:
        self._di_htf.update(bar.high.as_double(), bar.low.as_double(), bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._di_ltf.update(high, low, close)
        self._atr.handle_bar(bar)
        if not trade:
            return None
        if not self._di_ltf.initialized or not self._di_htf.initialized or not self._atr.initialized:
            return False
        ltf_up = self._di_ltf.plus_dm > self._di_ltf.minus_dm
        htf_up = self._di_htf.plus_dm > self._di_htf.minus_dm
        return ltf_up and htf_up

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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_reset(self) -> None:
        self._di_ltf.reset()
        self._di_htf.reset()
        self._atr.reset()
        self._stop_price = 0.0
        self._tracking = False
        self._exit_pending = False
