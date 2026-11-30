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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-diagonal-layered-rsi-long"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MtfDiagonalLayeredRsiLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf1_bar_spec: str = "3-DAY-LAST-EXTERNAL"
    htf2_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    rsi_length: PositiveInt = 7
    overbought: PositiveFloat = 80.0
    oversold: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfDiagonalLayeredRsiLong(Strategy):
    """Diagonal multi-timeframe RSI oversold entry with RSI overbought exit.

    FMZ index 4066 (Multi-Timeframe-Diagonally-Layered-RSI-Strategy.md).
    Long when current RSI crosses above oversold while both HTF RSIs are below
    oversold, or on HTF oversold crossover with all RSIs above oversold. Exit on
    ``crossunder(rsi, overbought)``. Long-only. Source backtest ``period: 1d``;
    author chart 1m/3m/5m remapped to ``1-DAY`` + ``3-DAY`` + ``1-WEEK`` (Binance
    has no 5d). HTF RSI uses prior completed bar value per Pine ``rsi[1]``.

    Changelog 2026-08-18: HTF oversold/overbought level checks use current HTF RSI
    (Pine ``rsi2``/``rsi3``), not the prior-bar HTF values used only for crosses.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The source has no loss exit, so a
    ``stop_loss_pct``
    from the actual average fill (``avg_px_open``) is checked on every completed signal
    bar; it cancels open orders and closes reduce-only, latching until actually flat with
    nothing pending. A net position without a strategy position record, or an unexpected
    short, is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop and
    exit latch.
    Known port limitation kept unchanged: Nautilus RSI values are 0-1 while the
    oversold/overbought thresholds are 0-100, so the default preset cannot trigger.
    """

    def __init__(self, config: MtfDiagonalLayeredRsiLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self.htf1_bar_type = _derive_bar_type(config.instrument_id, config.htf1_bar_spec)
        self.htf2_bar_type = _derive_bar_type(config.instrument_id, config.htf2_bar_spec)
        length = int(config.rsi_length)
        self._rsi = RelativeStrengthIndex(length, ma_type=MovingAverageType.WILDER)
        self._rsi_htf1 = RelativeStrengthIndex(length, ma_type=MovingAverageType.WILDER)
        self._rsi_htf2 = RelativeStrengthIndex(length, ma_type=MovingAverageType.WILDER)
        self._prev_rsi: float | None = None
        self._prev_rsi_htf1: float | None = None
        self._prev_rsi_htf2: float | None = None
        self._htf1_rsi = 0.0
        self._htf2_rsi = 0.0
        self._htf1_ready = False
        self._htf2_ready = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf1_bar_type, start=start)
        self.request_bars(self.htf2_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf1_bar_type)
        self.subscribe_bars(self.htf2_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)
        elif data.bar_type == self.htf1_bar_type:
            self._advance_htf1(data.close.as_double())
        elif data.bar_type == self.htf2_bar_type:
            self._advance_htf2(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf1_bar_type:
            self._advance_htf1(bar.close.as_double())
            return
        if bar.bar_type == self.htf2_bar_type:
            self._advance_htf2(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        buy_sig, sell_sig = self._advance_signal(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short is closed rather than held.
        risk_exit = is_short or (is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        ))
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if is_long and sell_sig:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if buy_sig and not is_long:
            self._enter(bar.close.as_double())

    def _advance_htf1(self, close: float) -> None:
        prev = float(self._rsi_htf1.value) if self._rsi_htf1.initialized else None
        self._rsi_htf1.update_raw(close)
        if self._rsi_htf1.initialized:
            if prev is not None:
                self._prev_rsi_htf1 = prev
            self._htf1_rsi = float(self._rsi_htf1.value)
            self._htf1_ready = self._prev_rsi_htf1 is not None

    def _advance_htf2(self, close: float) -> None:
        prev = float(self._rsi_htf2.value) if self._rsi_htf2.initialized else None
        self._rsi_htf2.update_raw(close)
        if self._rsi_htf2.initialized:
            if prev is not None:
                self._prev_rsi_htf2 = prev
            self._htf2_rsi = float(self._rsi_htf2.value)
            self._htf2_ready = self._prev_rsi_htf2 is not None

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_rsi = self._prev_rsi
        self._rsi.update_raw(close)
        buy_sig = sell_sig = False
        if (
            trade
            and self._rsi.initialized
            and self._htf1_ready
            and self._htf2_ready
            and prev_rsi is not None
            and self._prev_rsi_htf1 is not None
            and self._prev_rsi_htf2 is not None
        ):
            rsi = float(self._rsi.value)
            os_level = float(self.config.oversold)
            ob_level = float(self.config.overbought)
            rsi2_prev = self._prev_rsi_htf1
            rsi3_prev = self._prev_rsi_htf2
            rsi2 = self._htf1_rsi
            rsi3 = self._htf2_rsi
            ht_cross = (
                _crossed_over(rsi2_prev, os_level, rsi2, os_level)
                and rsi3 > os_level
                and rsi > os_level
            ) or (
                _crossed_over(rsi3_prev, os_level, rsi3, os_level)
                and rsi2 > os_level
                and rsi > os_level
            )
            buy_sig = (
                _crossed_over(prev_rsi, os_level, rsi, os_level)
                and rsi2 < os_level
                and rsi3 < os_level
            ) or ht_cross
            sell_sig = _crossed_under(prev_rsi, ob_level, rsi, ob_level)
        if self._rsi.initialized:
            self._prev_rsi = float(self._rsi.value)
        return buy_sig, sell_sig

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """stop_loss_pct from the actual average fill; missing record means exit."""
        entry = self._strategy_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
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
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf1_bar_type)
        self.unsubscribe_bars(self.htf2_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._rsi_htf1.reset()
        self._rsi_htf2.reset()
        self._prev_rsi = None
        self._prev_rsi_htf1 = None
        self._prev_rsi_htf2 = None
        self._htf1_rsi = 0.0
        self._htf2_rsi = 0.0
        self._htf1_ready = False
        self._htf2_ready = False
        self._exit_pending = False
