from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-touch-mtf-bracket"


class SmaTouchMtfBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sl_bar_spec: str = "1-MINUTE-LAST-EXTERNAL"
    sma_length: PositiveInt = 200
    alert_precision: float = 0.0
    stop_loss_buffer: float = 0.0
    target_points: PositiveFloat = 150.0
    stop_loss_points: PositiveFloat = 20.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class SmaTouchMtfBracket(Strategy):
    """SMA touch reclaim entries with 1m bracket exits.

    FMZ index 3235 (SMA-based-Trading-Strategy-for-BankNifty-Futures.md).
    Entries on 5m when prior bar touched SMA and body clears the line; exits on
    1m close vs SMA buffer, fixed point stop/target, or session close. Source
    ``timeFrame=5`` / ``slTimeFrame=1`` → 5-MINUTE entries and 1-MINUTE exits.
    India ``hour==15`` session exit omitted (24/7 crypto). Absolute point
    stop/target keep Pine defaults; managed order_fraction sizing replaces fixed qty.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``);
    entries stay flat-only. The source point stop (``stop_loss_points`` from the entry,
    recovered from the strategy position's actual average entry after a restart) is the
    loss exit and is checked on every 1-minute close even before the SMA is ready; a net
    position without a strategy position record is closed. Every exit cancels open orders
    and latches reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: SmaTouchMtfBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.stop_loss_points < 0.01:
            raise ValueError("stop_loss_points must be >= 0.01")
        if config.stop_loss_buffer < 0.0 or config.alert_precision < 0.0:
            raise ValueError("stop_loss_buffer and alert_precision must be >= 0")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        parts = str(config.instrument_id).split(".", 1)
        symbol = parts[0]
        venue = parts[1] if len(parts) > 1 else "BINANCE"
        self.sl_bar_type = BarType.from_str(f"{symbol}.{venue}-{config.sl_bar_spec}")
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_sma: float | None = None
        self._sma_value: float | None = None
        self._entry_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.sl_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.sl_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance_signal(data, trade=False)
            elif data.bar_type == self.sl_bar_type:
                pass

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.sl_bar_type:
            self._check_exit(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return
        up_alert, down_alert = self._advance_signal(bar, trade=True)
        in_position = self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id,
        )
        if self._exit_pending and self._latch_exit(in_position):
            return
        if self._has_pending() or in_position:
            return
        close = bar.close.as_double()
        if up_alert:
            self._enter(OrderSide.BUY, close)
        elif down_alert:
            self._enter(OrderSide.SELL, close)

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._sma.update_raw(close)
        up_alert = False
        down_alert = False
        if self._sma.initialized and self._prev_high is not None and self._prev_low is not None:
            sma = float(self._sma.value)
            prev_sma = self._prev_sma if self._prev_sma is not None else sma
            precision = float(self.config.alert_precision)
            touch_above = (self._prev_high + precision) > prev_sma and self._prev_low < prev_sma
            touch_below = (self._prev_low - precision) < prev_sma and self._prev_high > prev_sma
            touch = touch_above or touch_below
            cross_above = min(open_, close) > sma
            cross_below = max(open_, close) < sma
            up_alert = touch and cross_above
            down_alert = touch and cross_below
            self._sma_value = sma
        self._prev_high = high
        self._prev_low = low
        self._prev_sma = float(self._sma.value) if self._sma.initialized else None
        if not trade:
            return False, False
        return up_alert, down_alert

    def _check_exit(self, sl_close: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            self._latch_exit(is_long or is_short)
            return
        if not is_long and not is_short:
            return
        if self._has_pending():
            return
        entry = self._entry_price
        if entry is None:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if positions and float(positions[0].avg_px_open) > 0.0:
                entry = float(positions[0].avg_px_open)
                self._entry_price = entry
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._latch_exit(True)
            return
        sma = self._sma_value
        buffer_ = float(self.config.stop_loss_buffer)
        target = float(self.config.target_points)
        stop_pts = float(self.config.stop_loss_points)
        if is_long:
            long_exit = (
                (sma is not None and sl_close < (sma - buffer_))
                or sl_close < (entry - stop_pts)
                or sl_close > (entry + target)
            )
            if long_exit:
                self._entry_price = None
                self._latch_exit(True)
        else:
            short_exit = (
                (sma is not None and sl_close > (sma + buffer_))
                or sl_close > (entry + stop_pts)
                or sl_close < (entry - target)
            )
            if short_exit:
                self._entry_price = None
                self._latch_exit(True)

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
        self._entry_price = price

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
        self.unsubscribe_bars(self.sl_bar_type)

    def on_reset(self) -> None:
        self._sma.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_sma = None
        self._sma_value = None
        self._entry_price = None
        self._exit_pending = False
