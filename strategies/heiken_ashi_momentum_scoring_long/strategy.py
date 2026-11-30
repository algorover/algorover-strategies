from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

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


def rate_of_return(price1: float, price2: float) -> float:
    if price2 == 0.0:
        return 0.0
    return (price1 / price2 - 1.0) * 100.0


def monthly_ha(o: float, h: float, l: float, c: float, prev_ha_o: float | None, prev_ha_c: float | None) -> tuple[float, float]:
    ha_close = (o + h + l + c) / 4.0
    if prev_ha_o is None or prev_ha_c is None:
        ha_open = (o + c) / 2.0
    else:
        ha_open = (prev_ha_o + prev_ha_c) / 2.0
    return ha_open, ha_close


STRATEGY_SLUG = "heiken-ashi-momentum-scoring-long"


class HeikenAshiMomentumScoringLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 400
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.24


class HeikenAshiMomentumScoringLong(Strategy):
    """Heikin Ashi monthly momentum scoring long-only stance.

    FMZ index 3074 (Heiken-Ashi-Momentum-Quant-Strategy.md). Executable Pine computes
    Heikin Ashi on daily bars, rolls monthly HA OHLC via ``request.security``, and
    trades ``longCondition = _1monclose > Scoring_price`` with
    ``Scoring_price = _1monclose * (1 - CS)`` where ``CS = (m0+m2+m5)/100`` from
    monthly HA returns. Exit when ``_1monclose < Scoring_price``. Unused limit/day
    branches and ``shortCondition`` are omitted. Heikin Ashi is computed from bar
    OHLC in-strategy (no HA bar type). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Monthly security is approximated by aggregating daily bars into calendar months.
    ``notional_fraction`` replaces fixed Pine qty.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; one long position, no adds. The added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed signal bar low
    breaches the percentage below the actual average entry price, then latches (cancel
    open orders, keep closing) until flat with nothing pending. A position without a
    strategy position record (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: HeikenAshiMomentumScoringLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._cur_month: tuple[int, int] | None = None
        self._cur_ohlc: tuple[float, float, float, float] | None = None
        self._monthly_ha_open: deque[float] = deque(maxlen=12)
        self._monthly_ha_close: deque[float] = deque(maxlen=12)
        self._last_ha_o: float | None = None
        self._last_ha_c: float | None = None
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
        long_sig, exit_sig = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if exit_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if long_sig and not in_position:
            self._enter(OrderSide.BUY, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        month_key = (dt.year, dt.month)
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()

        if self._cur_month is not None and month_key != self._cur_month and self._cur_ohlc is not None:
            self._finalize_month(self._cur_ohlc)

        if self._cur_month is None or month_key != self._cur_month:
            self._cur_month = month_key
            self._cur_ohlc = (o, h, l, c)
        else:
            co, _, cl, _ = self._cur_ohlc
            self._cur_ohlc = (co, max(self._cur_ohlc[1], h), min(cl, l), c)

        long_sig = exit_sig = False
        if not trade or self._cur_ohlc is None or len(self._monthly_ha_close) < 6:
            return long_sig, exit_sig

        monopen, monclose = monthly_ha(*self._cur_ohlc, self._last_ha_o, self._last_ha_c)
        prev_close = self._monthly_ha_close[-1]
        prev_open = self._monthly_ha_open[-1]
        open_2 = self._monthly_ha_open[-2]
        open_5 = self._monthly_ha_open[-5]
        open_6 = self._monthly_ha_open[-6]

        m0 = rate_of_return(monclose, monopen)
        m2 = rate_of_return(monclose, open_2)
        m5 = rate_of_return(monclose, open_5)
        cs = (m0 + m2 + m5) / 100.0
        scoring_price = prev_close * (1.0 - cs)

        long_sig = prev_close > scoring_price
        exit_sig = prev_close < scoring_price
        return long_sig, exit_sig

    def _finalize_month(self, ohlc: tuple[float, float, float, float]) -> None:
        ha_o, ha_c = monthly_ha(ohlc[0], ohlc[1], ohlc[2], ohlc[3], self._last_ha_o, self._last_ha_c)
        self._monthly_ha_open.append(ha_o)
        self._monthly_ha_close.append(ha_c)
        self._last_ha_o = ha_o
        self._last_ha_c = ha_c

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

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._cur_month = None
        self._cur_ohlc = None
        self._monthly_ha_open.clear()
        self._monthly_ha_close.clear()
        self._last_ha_o = None
        self._last_ha_c = None
