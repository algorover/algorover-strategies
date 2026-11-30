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


STRATEGY_SLUG = "var-ott-breakout-long"


def var_ma_next(prev: float | None, src: float, length: int, vud_sum: float, vdd_sum: float) -> float:
    valpha = 2.0 / (length + 1.0)
    vcmo = 0.0 if (vud_sum + vdd_sum) == 0.0 else (vud_sum - vdd_sum) / (vud_sum + vdd_sum)
    if prev is None:
        return valpha * abs(vcmo) * src
    return valpha * abs(vcmo) * src + (1.0 - valpha * abs(vcmo)) * prev


class VarOttBreakoutLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 5
    percent: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VarOttBreakoutLong(Strategy):
    """VAR moving-average OTT channel long with close-only exit.

    FMZ index 3158 (Dual-Moving-Average-Intelligent-Tracking-Trading-Strategy.md).
    Executable Pine builds a VAR(``ma_length``) centerline, ratcheting long/short stops, direction state,
    and OTT band; long on ``crossover(close, OTT)`` and flat on ``crossunder(close, OTT)``.
    Unused date filter always true; unused ``wt_n1`` / ``wt_n2`` inputs omitted. Default MA type
    VAR kept. Source chart ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    2026-08-13: VAR seed uses ``valpha * abs(vCMO) * src`` like Pine ``nz(prev)=0``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); one long position, no entry
    while a position or pending order exists. The source has no price loss exit
    (only the OTT crossunder exit), so a ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``)
    is checked on completed bars; it cancels open orders and closes reduce-only,
    latched until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, percent loss exit from
    avg_px_open and exit latch.
    """

    def __init__(self, config: VarOttBreakoutLongConfig) -> None:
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
        length = int(config.ma_length)
        self._src_history: list[float] = []
        self._vud: list[float] = []
        self._vdd: list[float] = []
        self._mavg: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._dir = 1
        self._ott: float | None = None
        self._prev_close: float | None = None
        self._prev_ott: float | None = None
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        long_sig, exit_sig = self._advance(close, trade=True)
        trade_id = self.config.instrument_id
        in_position = self.portfolio.is_net_long(trade_id)
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._has_pending():
            return
        if in_position and exit_sig:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if long_sig and not in_position:
            self._enter(OrderSide.BUY, close)

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool]:
        length = int(self.config.ma_length)
        pct = float(self.config.percent)
        prev_close = self._prev_close
        prev_ott = self._prev_ott

        vud1 = close - self._src_history[-1] if self._src_history and close > self._src_history[-1] else 0.0
        vdd1 = self._src_history[-1] - close if self._src_history and close < self._src_history[-1] else 0.0
        self._src_history.append(close)
        self._vud.append(vud1)
        self._vdd.append(vdd1)
        if len(self._src_history) > length:
            self._src_history.pop(0)
            self._vud.pop(0)
            self._vdd.pop(0)
        vud_sum = sum(self._vud)
        vdd_sum = sum(self._vdd)
        self._mavg = var_ma_next(self._mavg, close, length, vud_sum, vdd_sum)

        long_sig = exit_sig = False
        if self._mavg is not None:
            mavg = self._mavg
            fark = mavg * pct * 0.01
            long_stop = mavg - fark
            long_stop_prev = self._long_stop if self._long_stop is not None else long_stop
            if mavg > long_stop_prev:
                long_stop = max(long_stop, long_stop_prev)
            short_stop = mavg + fark
            short_stop_prev = self._short_stop if self._short_stop is not None else short_stop
            if mavg < short_stop_prev:
                short_stop = min(short_stop, short_stop_prev)
            direction = self._dir
            if direction == -1 and mavg > short_stop_prev:
                direction = 1
            elif direction == 1 and mavg < long_stop_prev:
                direction = -1
            mt = long_stop if direction == 1 else short_stop
            ott = mt * (200.0 + pct) / 200.0 if mavg > mt else mt * (200.0 - pct) / 200.0
            self._long_stop = long_stop
            self._short_stop = short_stop
            self._dir = direction
            self._ott = ott
            if trade and prev_close is not None and prev_ott is not None:
                long_sig = prev_close <= prev_ott and close > ott
                exit_sig = prev_close >= prev_ott and close < ott
            self._prev_ott = ott
        self._prev_close = close
        return long_sig, exit_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._src_history.clear()
        self._vud.clear()
        self._vdd.clear()
        self._mavg = None
        self._long_stop = None
        self._short_stop = None
        self._dir = 1
        self._ott = None
        self._prev_close = None
        self._prev_ott = None
        self._exit_pending = False
