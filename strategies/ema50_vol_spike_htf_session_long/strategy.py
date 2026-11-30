from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema50-vol-spike-htf-session-long"


class Ema50VolSpikeHtfSessionLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    ema_length: PositiveInt = 50
    volume_sma_length: PositiveInt = 20
    volume_multiplier: PositiveFloat = 1.5
    exit_hour: int = 15
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema50VolSpikeHtfSessionLong(Strategy):
    """Three-minute EMA uptrend with volume spike and hourly filter, session exits.

    FMZ index 5768 (高频量化交易中的趋势匹配与退出优化策略-High-Frequency-Quantitative-Trading-Strategy-with-Trend-Matching-and-Exit-Optimization.md).
    Long when close above 3-minute EMA50, volume exceeds 1.5× its 20-bar SMA, and close
    is above 1-hour EMA50. Exit when close reaches the UTC session high or at ``exit_hour``
    UTC. Source 3m/1h → ``3-MINUTE-LAST-EXTERNAL`` + ``1-HOUR-LAST-EXTERNAL``; Pine
    stock open at 09:00 mapped to UTC midnight day-high reset.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; entries open only when flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    3-minute bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: Ema50VolSpikeHtfSessionLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0 <= config.exit_hour <= 23:
            raise ValueError("exit_hour must be between 0 and 23")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.htf_bar_spec}",
        )
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._htf_ema = ExponentialMovingAverage(int(config.ema_length))
        self._volume_sma = SimpleMovingAverage(int(config.volume_sma_length))
        self._session_date: date | None = None
        self._day_high = 0.0
        self._htf_ema_value = 0.0
        self._exit_pending = False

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
        if isinstance(data, Bar):
            if data.bar_type == self.htf_bar_type:
                self._update_htf_ema(data)
            elif data.bar_type == self.signal_bar_type:
                self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.htf_bar_type:
            self._update_htf_ema(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, _ = self._advance(bar, trade=True)
        close = bar.close.as_double()
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if is_long:
            hit_day_high = self._day_high > 0.0 and close >= self._day_high
            hit_time = bar_time.hour == int(self.config.exit_hour) and bar_time.minute >= 0
            if hit_day_high or hit_time:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False

        if self._has_pending():
            return

        if long_sig and not is_long and not is_short:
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

    def _update_htf_ema(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._htf_ema.update_raw(close)
        if self._htf_ema.initialized:
            self._htf_ema_value = float(self._htf_ema.value)

    def _update_day_high(self, bar_time: datetime, high: float) -> None:
        bar_date = bar_time.date()
        if self._session_date != bar_date:
            self._session_date = bar_date
            self._day_high = high
        else:
            self._day_high = max(self._day_high, high)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        volume = bar.volume.as_double()
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        self._update_day_high(bar_time, high)
        self._ema.update_raw(close)
        self._volume_sma.update_raw(volume)
        long_sig = False
        if (
            trade
            and self._ema.initialized
            and self._volume_sma.initialized
            and self._htf_ema.initialized
        ):
            ema = float(self._ema.value)
            vol_avg = float(self._volume_sma.value)
            is_volume_spike = volume > vol_avg * float(self.config.volume_multiplier)
            is_htf_up = close > self._htf_ema_value
            long_sig = close > ema and is_volume_spike and is_htf_up
        return long_sig, False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._htf_ema.reset()
        self._volume_sma.reset()
        self._session_date = None
        self._day_high = 0.0
        self._htf_ema_value = 0.0
        self._exit_pending = False
