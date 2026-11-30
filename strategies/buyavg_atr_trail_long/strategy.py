from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class BuyavgAtrTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    atr_period: PositiveInt = 14
    atr_mult: PositiveFloat = 4.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90


class BuyavgAtrTrailLong(Strategy):
    """Long-only ATR trailing-stop stance with buyavg entry trigger.

    FMZ index 3387 — ATR-Based-Trend-Tracking-Strategy.md. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. ``pos`` follows the Pine ATR trail state machine
    (``1`` bullish / ``-1`` bearish). Enter long when ``pos`` flips to ``1``;
    close when ``pos == -1``. ``ShortPosition`` default false — short leg omitted.
    Pine submits a limit at ``buyavg`` while ``pos==1``; this port uses market on
    the ``pos`` transition bar (framework limit-fill approximation).

    Changelog 2026-08-14: initial port; optional percent stop branch omitted
    (``useSL`` default false).
    """

    def __init__(self, config: BuyavgAtrTrailLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._trail_sl: float | None = None
        self._pos = 0
        self._prev_close: float | None = None
        self._prev_trail: float | None = None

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
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        enter_long, exit_long = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if enter_long and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._atr.update_raw(high, low, close)
        if not self._atr.initialized:
            return None

        n_loss = float(self.config.atr_mult) * self._atr.value
        prev_trail = self._trail_sl if self._trail_sl is not None else 0.0
        prev_close = self._prev_close
        prev_pos = self._pos

        if prev_close is None:
            self._trail_sl = close - n_loss if close > prev_trail else close + n_loss
            self._prev_close = close
            self._prev_trail = self._trail_sl
            return None

        prev_trail_val = self._prev_trail if self._prev_trail is not None else prev_trail
        if close > prev_trail_val:
            candidate = close - n_loss
        else:
            candidate = close + n_loss
        if close < prev_trail_val and prev_close < prev_trail_val:
            trail = min(prev_trail_val, close + n_loss)
        else:
            trail = candidate
        if close > prev_trail_val and prev_close > prev_trail_val:
            trail = max(prev_trail_val, close - n_loss)

        if prev_close > prev_trail_val and close < prev_trail_val:
            pos = -1
        elif prev_close < prev_trail_val and close > prev_trail_val:
            pos = 1
        else:
            pos = prev_pos

        enter_long = pos == 1 and prev_pos != 1
        exit_long = pos == -1

        self._trail_sl = trail
        self._pos = pos
        self._prev_close = close
        self._prev_trail = trail
        if not trade:
            return None
        return enter_long, exit_long

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
                strategy_slug="buyavg-atr-trail-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="buyavg-atr-trail-long", instrument_id=str(self.config.instrument_id),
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
        self._atr.reset()
        self._trail_sl = None
        self._pos = 0
        self._prev_close = self._prev_trail = None

        return True
