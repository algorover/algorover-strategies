from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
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

STRATEGY_SLUG = "mtf-ema-rsi-atr-trail-bracket"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class MtfEmaRsiAtrTrailBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    ema_short_period: PositiveInt = 9
    ema_long_period: PositiveInt = 21
    rsi_period: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    take_profit_atr_multiplier: PositiveFloat = 2.0
    htf_ema_enabled: bool = True
    trade_direction: str = "Both"
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfEmaRsiAtrTrailBracket(Strategy):
    """EMA cross with daily filter, RSI gate, and ATR trail bracket exits.

    FMZ index 3811 (Multi-Timeframe-Trend-Following-Strategy-with-ATR-Volatility-Management.md).
    Executable Pine: ``crossover/crossunder`` EMA9/21 with RSI overbought/oversold filter and
    optional higher-TF EMA21 bias; in-position ATR ratcheting stop plus ATR take-profit refreshed
    each bar. Source ``period: 1d`` + ``request.security(..., \"D\", ...)`` → ``1-DAY`` chart and
    filter feed.     ``order_fraction`` (managed sizing) replaces Pine default qty.
    2026-08-17 review: trail exits on bar close like Pine ``exitLongCondition`` (not intrabar extremes).

    Changelog 2026-09-26 (Strategy Refactor V3): openings use the shared capital-fraction
    decision with the Runtime exposure snapshot (replacing the balance notional_fraction).
    An opposite signal closes reduce-only first and opens only in ``on_position_closed``
    once flat with nothing pending. Trail exits latch reduce-only closes until actually
    flat. After a restart the trail is seeded from ``avg_px_open`` - ATR x multiplier; a
    position without a strategy position record or without a usable ATR is closed.
    Note: the NautilusTrader RSI is on a 0-1 scale while the gates use 0-100 thresholds
    (kept unchanged by owner decision).
    """

    def __init__(self, config: MtfEmaRsiAtrTrailBracketConfig) -> None:
        super().__init__(config)
        if config.ema_short_period >= config.ema_long_period:
            raise ValueError("ema_short_period must be less than ema_long_period")
        if config.trade_direction not in ("Both", "Long", "Short"):
            raise ValueError("trade_direction must be Both, Long or Short")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_period))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_period))
        self._htf_ema_long = ExponentialMovingAverage(int(config.ema_long_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._prev_short: float | None = None
        self._prev_long: float | None = None
        self._htf_ema_val = 0.0
        self._htf_ready = False
        self._trail_stop = 0.0
        self._trail_take_profit = 0.0
        self._exit_pending = False
        self._entry_submitted = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        if self.config.htf_ema_enabled and self.htf_bar_type != self.signal_bar_type:
            self.request_bars(self.htf_bar_type, start=start)
            self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)
        elif data.bar_type == self.htf_bar_type:
            self._advance_htf(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        htf_bar = bar.bar_type == self.htf_bar_type
        if htf_bar:
            self._advance_htf(bar.close.as_double())
        if bar.bar_type != self.signal_bar_type:
            return

        # Risk exits run on every completed signal bar, including one equal to the HTF bar.
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._trail_exit_hit(close, is_long=is_long)
        if htf_bar:
            # Source routing: a signal bar equal to the HTF bar is not evaluated for signals.
            if self._exit_pending or risk_hit:
                self._latch_exit(in_position)
            return

        long_sig, short_sig = self._advance_signal(bar, trade=True)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending() or (not long_sig and not short_sig):
            return

        direction = self.config.trade_direction
        if long_sig and direction in ("Both", "Long") and not is_long:
            self._open_or_flip(OrderSide.BUY, close, flip=is_short)
        elif short_sig and direction in ("Both", "Short") and not is_short:
            self._open_or_flip(OrderSide.SELL, close, flip=is_long)

    def _trail_exit_hit(self, close: float, *, is_long: bool) -> bool:
        """Ratchet the ATR trail on the bar close; True when the position must be closed."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not self._atr.initialized:
            # No strategy position record, or no ATR to define the trail: exit, do not hold.
            return True
        atr = float(self._atr.value)
        mult = float(self.config.atr_multiplier)
        if self._trail_stop <= 0.0 and not self._entry_submitted:
            # Restart without trail state: seed the trail from the actual average fill.
            entry = float(positions[0].avg_px_open)
            self._trail_stop = entry - atr * mult if is_long else entry + atr * mult
        if is_long:
            candidate = close - atr * mult
            self._trail_stop = (
                candidate if self._trail_stop <= 0.0 else max(self._trail_stop, candidate)
            )
            self._trail_take_profit = close + atr * float(self.config.take_profit_atr_multiplier)
            return close <= self._trail_stop or close >= self._trail_take_profit
        candidate = close + atr * mult
        self._trail_stop = (
            candidate if self._trail_stop <= 0.0 else min(self._trail_stop, candidate)
        )
        self._trail_take_profit = close - atr * float(self.config.take_profit_atr_multiplier)
        return close >= self._trail_stop or close <= self._trail_take_profit

    def _open_or_flip(self, side: OrderSide, price: float, *, flip: bool) -> None:
        if flip:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        self._clear_trail()
        self._entry_submitted = self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._clear_trail()
            self._entry_submitted = False
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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
        self._entry_submitted = False
        self._clear_trail()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance_htf(self, close: float) -> None:
        self._htf_ema_long.update_raw(close)
        if self._htf_ema_long.initialized:
            self._htf_ema_val = float(self._htf_ema_long.value)
            self._htf_ready = True

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_short = self._prev_short
        prev_long = self._prev_long
        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        if self.config.htf_ema_enabled and self.signal_bar_type == self.htf_bar_type:
            self._advance_htf(close)

        long_sig = short_sig = False
        if (
            trade
            and self._ema_short.initialized
            and self._ema_long.initialized
            and self._rsi.initialized
            and prev_short is not None
            and prev_long is not None
        ):
            short_val = float(self._ema_short.value)
            long_val = float(self._ema_long.value)
            rsi_val = float(self._rsi.value)
            htf_ok_long = (
                not self.config.htf_ema_enabled
                or not self._htf_ready
                or close > self._htf_ema_val
            )
            htf_ok_short = (
                not self.config.htf_ema_enabled
                or not self._htf_ready
                or close < self._htf_ema_val
            )
            long_sig = (
                prev_short <= prev_long
                and short_val > long_val
                and rsi_val < float(self.config.rsi_overbought)
                and htf_ok_long
            )
            short_sig = (
                prev_short >= prev_long
                and short_val < long_val
                and rsi_val > float(self.config.rsi_oversold)
                and htf_ok_short
            )

        if self._ema_short.initialized and self._ema_long.initialized:
            self._prev_short = float(self._ema_short.value)
            self._prev_long = float(self._ema_long.value)
        return long_sig, short_sig

    def _clear_trail(self) -> None:
        self._trail_stop = 0.0
        self._trail_take_profit = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.unsubscribe_bars(self.signal_bar_type)
        if self.config.htf_ema_enabled:
            self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._ema_short.reset()
        self._ema_long.reset()
        self._htf_ema_long.reset()
        self._rsi.reset()
        self._atr.reset()
        self._prev_short = None
        self._prev_long = None
        self._htf_ema_val = 0.0
        self._htf_ready = False
        self._clear_trail()
        self._exit_pending = False
        self._entry_submitted = False
        self._deferred_entry = None
