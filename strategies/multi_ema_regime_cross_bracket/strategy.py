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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-ema-regime-cross-bracket"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MultiEmaRegimeCrossBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_open_fast: PositiveInt = 11
    long_open_slow: PositiveInt = 33
    long_close_fast: PositiveInt = 3
    long_close_slow: PositiveInt = 40
    short_open_fast: PositiveInt = 5
    short_open_slow: PositiveInt = 11
    short_close_fast: PositiveInt = 4
    short_close_slow: PositiveInt = 7
    long_stop_loss_pct: PositiveFloat = 1.7
    short_stop_loss_pct: PositiveFloat = 0.4
    long_trend_period: PositiveInt = 144
    short_trend_period: PositiveInt = 89
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiEmaRegimeCrossBracket(Strategy):
    """Regime-filtered multi-EMA cross entries with percent stop exits.

    FMZ index 3288 (Adaptive-Trading-Strategy-Based-on-Multiple-EMA-Crossovers.md).
    Long opens on 11/33 cross above 144 EMA; shorts on 5/11 bear cross below 89 EMA.
    Separate close crosses and fixed-percent ``strategy.exit`` stops refreshed each bar.
    Source ``period: 12h`` on ``12-HOUR-LAST-EXTERNAL``. Managed ``order_fraction`` sizing
    replaces percent-of-equity Pine sizing.

    Changelog: 2026-08-14 — use independent close/entry checks (not elif) so
    same-bar ``closelong`` + ``openshort`` matches Pine separate ``if`` blocks.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). An entry while a position is
    still open (flip, or a same-bar close cross followed by the opposite open) closes
    reduce-only first and defers the entry until ``on_position_closed`` proves the account
    flat with no pending orders. The source percent stops from the actual average fill
    are compared on completed bars; a stop hit or a net position without a strategy
    position record cancels open orders and closes reduce-only, latched until actually
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open entries,
    unrecorded-position protection and exit latch.
    """

    def __init__(self, config: MultiEmaRegimeCrossBracketConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.long_stop_loss_pct < 100.0:
            raise ValueError("long_stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.short_stop_loss_pct < 100.0:
            raise ValueError("short_stop_loss_pct must be at least 0.1 and below 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._lof: float | None = None
        self._los: float | None = None
        self._lcf: float | None = None
        self._lcs: float | None = None
        self._sof: float | None = None
        self._sos: float | None = None
        self._scf: float | None = None
        self._scs: float | None = None
        self._lttl: float | None = None
        self._ltts: float | None = None
        self._prev_lof = self._prev_los = self._prev_lcf = self._prev_lcs = 0.0
        self._prev_sof = self._prev_sos = self._prev_scf = self._prev_scs = 0.0
        self._ema_ready = False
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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        prev_lof, prev_los = self._prev_lof, self._prev_los
        prev_lcf, prev_lcs = self._prev_lcf, self._prev_lcs
        prev_sof, prev_sos = self._prev_sof, self._prev_sos
        prev_scf, prev_scs = self._prev_scf, self._prev_scs

        self._lof = ema_next(self._lof, close, int(self.config.long_open_fast))
        self._los = ema_next(self._los, close, int(self.config.long_open_slow))
        self._lcf = ema_next(self._lcf, close, int(self.config.long_close_fast))
        self._lcs = ema_next(self._lcs, close, int(self.config.long_close_slow))
        self._sof = ema_next(self._sof, close, int(self.config.short_open_fast))
        self._sos = ema_next(self._sos, close, int(self.config.short_open_slow))
        self._scf = ema_next(self._scf, close, int(self.config.short_close_fast))
        self._scs = ema_next(self._scs, close, int(self.config.short_close_slow))
        self._lttl = ema_next(self._lttl, close, int(self.config.long_trend_period))
        self._ltts = ema_next(self._ltts, close, int(self.config.short_trend_period))

        if not self._ema_ready:
            if (
                self._lof is not None
                and self._los is not None
                and self._lcf is not None
                and self._lcs is not None
                and self._sof is not None
                and self._sos is not None
                and self._scf is not None
                and self._scs is not None
                and self._lttl is not None
                and self._ltts is not None
            ):
                self._prev_lof, self._prev_los = self._lof, self._los
                self._prev_lcf, self._prev_lcs = self._lcf, self._lcs
                self._prev_sof, self._prev_sos = self._sof, self._sos
                self._prev_scf, self._prev_scs = self._scf, self._scs
                self._ema_ready = True
            return

        assert (
            self._lof is not None
            and self._los is not None
            and self._lcf is not None
            and self._lcs is not None
            and self._sof is not None
            and self._sos is not None
            and self._scf is not None
            and self._scs is not None
            and self._lttl is not None
            and self._ltts is not None
        )

        open_long = crossed_over(prev_lof, prev_los, self._lof, self._los)
        close_long = crossed_over(prev_lcs, prev_lcf, self._lcs, self._lcf)
        open_short = crossed_over(prev_sos, prev_sof, self._sos, self._sof)
        close_short = crossed_over(prev_scf, prev_scs, self._scf, self._scs)

        self._prev_lof, self._prev_los = self._lof, self._los
        self._prev_lcf, self._prev_lcs = self._lcf, self._lcs
        self._prev_sof, self._prev_sos = self._sof, self._sos
        self._prev_scf, self._prev_scs = self._scf, self._scs

        if not trade:
            return
        self._trade(
            close, high, low,
            open_long=open_long, close_long=close_long,
            open_short=open_short, close_short=close_short,
        )

    def _trade(
        self, close: float, high: float, low: float, *,
        open_long: bool, close_long: bool, open_short: bool, close_short: bool,
    ) -> None:
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        if in_position and self._stop_hit(high, low, is_long=is_long):
            self._latch_exit(in_position)
            return

        exiting = False
        if close_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
            exiting = True

        if close_short and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False
            exiting = True

        if open_long and close > self._lttl and not is_long:
            side = OrderSide.BUY
        elif open_short and close < self._ltts and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the open position first; open only once actually flat.
            self._deferred_entry = (side, close)
            if not exiting:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if is_long:
            return low * 100.0 <= entry * (100.0 - float(self.config.long_stop_loss_pct))
        return high * 100.0 >= entry * (100.0 + float(self.config.short_stop_loss_pct))

    def _clear_exit_state(self) -> None:
        pass

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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
        self._clear_exit_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _strategy_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._lof = self._los = self._lcf = self._lcs = None
        self._sof = self._sos = self._scf = self._scs = None
        self._lttl = self._ltts = None
        self._ema_ready = False
        self._exit_pending = False
        self._deferred_entry = None
