from __future__ import annotations

from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.indicators import VolumeWeightedAveragePrice
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-vwap-volume-pulse-flip"


def _bar_utc_date(bar: Bar) -> date:
    return datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()


class EmaVwapVolumePulseFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 9
    slow_ema_length: PositiveInt = 20
    volume_ma_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaVwapVolumePulseFlip(Strategy):
    """EMA/VWAP/volume rising-edge entries with one-shot signal lock.

    FMZ index 3413 (基于成交量热图与实时价格的买卖策略-Buy-and-Sell-Volume-Heatmap-with-Real-Time-Price-Strategy.md).
    Executable entries use EMA9/EMA20/VWAP/volume MA conditions only; price-level heatmap
    arrays are plot-only and omitted. ``buy_signal`` / ``sell_signal`` fire once per
    backtest after ``signal_occurred`` latch. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Session VWAP reset per UTC day approximates Pine
    ``ta.vwap(close)``.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (replaces
    percent-of-equity sizing). The source has no loss exit, so an added
    ``stop_loss_pct`` stop from the actual average fill cancels orders and
    latches reduce-only closes until actually flat with no working orders (no
    entry on that bar). A flip closes reduce-only first and opens only once
    flat with no working orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, fill-based
    percent stop, exit latch and close-then-open flips.
    """

    def __init__(self, config: EmaVwapVolumePulseFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_length))
        self._volume_ma = SimpleMovingAverage(int(config.volume_ma_length))
        self.vwap = VolumeWeightedAveragePrice()
        self._session_date: date | None = None
        self._prev_buy_condition = False
        self._prev_sell_condition = False
        self._signal_occurred = False
        self._prev_close: float | None = None
        self._prev_open: float | None = None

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
        # A flip that could not open before this bar is stale; the new bar decides.
        self._pending_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and not self._exit_pending and self._stop_hit(
            long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
        ):
            self._exit_pending = True

        signal = self._advance(bar, trade=True)
        if self._exit_pending:
            self._run_exit_latch()
            return
        if self._has_pending() or signal is None:
            return

        close = bar.close.as_double()
        if signal == 1 and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signal == -1 and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        bar_date = _bar_utc_date(bar)
        if self._session_date != bar_date:
            self._session_date = bar_date
            self.vwap.reset()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        self.vwap.update_raw(close, volume, ts)
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        self._volume_ma.update_raw(volume)

        if (
            not self._fast_ema.initialized
            or not self._slow_ema.initialized
            or not self._volume_ma.initialized
            or not self.vwap.initialized
            or self.vwap.value <= 0.0
        ):
            self._stash_bar(open_, close)
            return None

        ema_fast = float(self._fast_ema.value)
        ema_slow = float(self._slow_ema.value)
        vwap_val = float(self.vwap.value)
        vol_ma = float(self._volume_ma.value)

        buy_condition = (
            close > ema_fast
            and close > vwap_val
            and volume > vol_ma
            and close > open_
            and low > ema_fast
            and low > vwap_val
        )
        sell_condition = (
            close < ema_fast
            and close < ema_slow
            and close < vwap_val
            and volume > vol_ma
        )
        two_red = (
            self._prev_close is not None
            and self._prev_open is not None
            and self._prev_close < self._prev_open
            and close < open_
        )

        buy_signal = buy_condition and not self._prev_buy_condition and not self._signal_occurred
        sell_signal = (
            (sell_condition and not self._prev_sell_condition and not self._signal_occurred)
            or (two_red and not self._signal_occurred)
        )

        self._prev_buy_condition = buy_condition
        self._prev_sell_condition = sell_condition
        if buy_signal or sell_signal:
            self._signal_occurred = True

        self._stash_bar(open_, close)

        if not trade:
            return None
        if buy_signal:
            return 1
        if sell_signal:
            return -1
        return None

    def _stash_bar(self, open_: float, close: float) -> None:
        self._prev_open = open_
        self._prev_close = close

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

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        # No strategy position record or fill price (e.g. after restart): exit, never hold blind.
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self._pending_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        """Open a deferred reversal only once flat with no working orders."""
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_entry = None
        side, price = pending
        self._enter(side, price)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._volume_ma.reset()
        self.vwap.reset()
        self._session_date = None
        self._prev_buy_condition = False
        self._prev_sell_condition = False
        self._signal_occurred = False
        self._prev_close = None
        self._prev_open = None
        self._exit_pending = False
        self._pending_entry = None
