from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "mtf-ema-spread-triple-stance-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class MtfEmaSpreadTripleStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    mid_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    short_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    fast_ema_length: PositiveInt = 21
    slow_ema_length: PositiveInt = 34
    mid_slow_ema_length: PositiveInt = 102
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfEmaSpreadTripleStanceFlip(Strategy):
    """Triple-timeframe EMA spread sign alignment long/short flip.

    FMZ index 5480 (跨时间帧移动平均线交易策Multi-Timeframe-Moving-Average-Trend-Trading-Strategy.md).
    Pine ``lnma/mdma/shma`` are fast EMA minus slow EMA spreads; long when all > 0,
    short when all < 0. Source D/180/15 → ``1-DAY`` / ``1-HOUR`` (180m unsupported) /
    ``15-MINUTE``; chart ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Ports executable
    ``mdma = ema(sh,fast) - ema(md,slow)`` cross-series mix verbatim.
    Changelog 2026-08-21: ``mid_slow_ema_length=102`` (= round(34×180/60)) on the
    remapped mid series only; daily/15m slow lengths stay 34.

    Changelog 2026-09-26 (Strategy Refactor V3): openings use the shared capital-fraction
    decision with the Runtime exposure snapshot (replacing the balance notional_fraction).
    An opposite stance closes reduce-only first and opens only in ``on_position_closed``
    once flat with nothing pending. The source has no loss exit, so ``stop_loss_pct`` from
    the actual average fill (``avg_px_open``) is checked on every completed signal bar
    (also after a restart); a position without a strategy position record is closed. Risk
    exits latch reduce-only closes until actually flat with nothing pending.
    """

    def __init__(self, config: MtfEmaSpreadTripleStanceFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not config.allow_long and not config.allow_short:
            raise ValueError("allow_long and allow_short cannot both be false")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = _derive_bar_type(config.instrument_id, config.daily_bar_spec)
        self.mid_bar_type = _derive_bar_type(config.instrument_id, config.mid_bar_spec)
        self.short_bar_type = _derive_bar_type(config.instrument_id, config.short_bar_spec)
        self._daily_fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._daily_slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._mid_slow = ExponentialMovingAverage(int(config.mid_slow_ema_length))
        self._short_fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._short_slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._lnma: float | None = None
        self._mdma: float | None = None
        self._shma: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (
            self.signal_bar_type,
            self.daily_bar_type,
            self.mid_bar_type,
            self.short_bar_type,
        ):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._route_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        blocked = False
        if bar.bar_type == self.signal_bar_type:
            # Risk exit runs on every completed signal bar, before any routing.
            blocked = self._risk_step(bar)
        self._route_bar(bar, trade=not blocked)

    def _risk_step(self, bar: Bar) -> bool:
        """Return True while a risk exit is in progress (no entry on that path)."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            return self._latch_exit(in_position)
        return False

    def _route_bar(self, bar: Bar, *, trade: bool) -> None:
        if bar.bar_type == self.daily_bar_type:
            self._update_daily(bar.close.as_double())
        elif bar.bar_type == self.mid_bar_type:
            self._update_mid(bar.close.as_double())
        elif bar.bar_type == self.short_bar_type:
            self._update_short(bar.close.as_double())
        elif bar.bar_type == self.signal_bar_type and trade:
            self._evaluate(bar.close.as_double())

    def _update_daily(self, close: float) -> None:
        self._daily_fast.update_raw(close)
        self._daily_slow.update_raw(close)
        if self._daily_fast.initialized and self._daily_slow.initialized:
            self._lnma = float(self._daily_fast.value) - float(self._daily_slow.value)

    def _update_mid(self, close: float) -> None:
        self._mid_slow.update_raw(close)

    def _update_short(self, close: float) -> None:
        self._short_fast.update_raw(close)
        self._short_slow.update_raw(close)
        if self._short_fast.initialized and self._short_slow.initialized:
            self._shma = float(self._short_fast.value) - float(self._short_slow.value)
        if self._short_fast.initialized and self._mid_slow.initialized:
            self._mdma = float(self._short_fast.value) - float(self._mid_slow.value)

    def _evaluate(self, close: float) -> None:
        if self._has_pending():
            return
        if self._lnma is None or self._mdma is None or self._shma is None:
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._lnma > 0.0 and self._mdma > 0.0 and self._shma > 0.0:
            if self.config.allow_long and not is_long:
                if is_short:
                    self._flip(OrderSide.BUY, close)
                else:
                    self._enter(OrderSide.BUY, close)
        elif self._lnma < 0.0 and self._mdma < 0.0 and self._shma < 0.0:
            if self.config.allow_short and not is_short:
                if is_long:
                    self._flip(OrderSide.SELL, close)
                else:
                    self._enter(OrderSide.SELL, close)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        for bar_type in (
            self.signal_bar_type,
            self.daily_bar_type,
            self.mid_bar_type,
            self.short_bar_type,
        ):
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._daily_fast.reset()
        self._daily_slow.reset()
        self._mid_slow.reset()
        self._short_fast.reset()
        self._short_slow.reset()
        self._lnma = None
        self._mdma = None
        self._shma = None
        self._exit_pending = False
        self._deferred_entry = None
