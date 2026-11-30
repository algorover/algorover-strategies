from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _PineSupertrend:
    def __init__(self, period: int, factor: float) -> None:
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_supertrend is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.supertrend = lower_band if direction == -1 else upper_band
        return self.supertrend

    def reset(self) -> None:
        self.__init__(self.period, self.factor)


STRATEGY_SLUG = "mtf-supertrend-align-long"


class MtfSupertrendAlignLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    st_15m_spec: str = "15-MINUTE-LAST-EXTERNAL"
    st_5m_spec: str = "5-MINUTE-LAST-EXTERNAL"
    st_3m_spec: str = "3-MINUTE-LAST-EXTERNAL"
    atr_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfSupertrendAlignLong(Strategy):
    """Long when Supertrend aligns bullish across 15m/5m/3m and chart TF.

    FMZ index 4028 (Multi-Timeframe-Supertrend-Dynamic-Trend-Trading-Algorithm.md).
    Pine ``period: 1d`` chart close vs 15m/5m/2m ``request.security`` Supertrends plus chart
    ``ta.supertrend``; sell when close < 5m ST. Pine ``2`` unsupported on Binance →
    ``3-MINUTE-LAST-EXTERNAL``. Signal bar ``1-DAY-LAST-EXTERNAL``. Session filter hardcoded
    ``true`` in Pine — not replicated. Review 2026-08-18: chart TF was 5m (duplicated 5m leg).

    Managed runtime contract (Strategy Refactor V3): opening orders go only through the
    shared capital-fraction decision with the Runtime exposure snapshot, one long position
    entered only from flat with nothing pending. The added ``stop_loss_pct`` loss exit (not
    in the source) closes reduce-only when a completed daily bar low breaches the
    percentage below the actual average entry price, then latches (cancel open orders, keep
    closing) until flat with nothing pending; no entry on that path. A position without a
    strategy position record (for example after a restart) is closed.
    """

    def __init__(self, config: MtfSupertrendAlignLongConfig) -> None:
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
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        period = int(config.atr_period)
        factor = float(config.supertrend_factor)
        self._st_current = _PineSupertrend(period, factor)
        self._st_15m = _PineSupertrend(period, factor)
        self._st_5m = _PineSupertrend(period, factor)
        self._st_3m = _PineSupertrend(period, factor)
        self.bar_15m = _derive_bar_type(config.instrument_id, config.st_15m_spec)
        self.bar_5m = _derive_bar_type(config.instrument_id, config.st_5m_spec)
        self.bar_3m = _derive_bar_type(config.instrument_id, config.st_3m_spec)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (self.signal_bar_type, self.bar_15m, self.bar_5m, self.bar_3m):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.signal_bar_type:
            self._advance_main(data, trade=False)
        else:
            self._update_htf(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type != self.signal_bar_type:
            self._update_htf(bar)
            return

        signals = self._advance_main(bar, trade=True)
        if self._risk_exit(bar):
            return
        if signals is None or self._has_pending():
            return
        buy_sig, sell_sig = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        close = bar.close.as_double()

        if sell_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif buy_sig and not is_long:
            self._enter(OrderSide.BUY, close)

    def _update_htf(self, bar: Bar) -> None:
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        if bar.bar_type == self.bar_15m:
            self._st_15m.update(h, l, c)
        elif bar.bar_type == self.bar_5m:
            self._st_5m.update(h, l, c)
        elif bar.bar_type == self.bar_3m:
            self._st_3m.update(h, l, c)

    def _advance_main(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        if self.signal_bar_type == self.bar_5m:
            self._st_5m.update(h, l, c)
        st_cur = self._st_current.update(h, l, c)
        if st_cur is None:
            return None
        st_15 = self._st_15m.supertrend
        st_5 = self._st_5m.supertrend
        st_3 = self._st_3m.supertrend
        if st_15 is None or st_5 is None or st_3 is None:
            return None

        is_up_15 = c > st_15
        is_up_5 = c > st_5
        is_up_3 = c > st_3
        is_up_cur = c > st_cur

        if not trade:
            return None

        buy = is_up_15 and is_up_5 and is_up_3 and is_up_cur
        sell = c < st_5
        return buy, sell

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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
        """Percent stop from the actual average entry, checked on a completed bar."""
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
        for bar_type in (self.signal_bar_type, self.bar_15m, self.bar_5m, self.bar_3m):
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._st_current.reset()
        self._st_15m.reset()
        self._st_5m.reset()
        self._st_3m.reset()
