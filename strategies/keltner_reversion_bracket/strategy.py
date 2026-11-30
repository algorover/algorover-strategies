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

STRATEGY_SLUG = "keltner-reversion-bracket"


class WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class KeltnerReversionBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    kc_length: PositiveInt = 35
    kc_multiplier: PositiveFloat = 1.5
    stop_kc_multiplier: PositiveFloat = 3.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class KeltnerReversionBracket(Strategy):
    """Keltner channel close-outside then close-inside reversion with band brackets.

    FMZ index 5542 (通道回归交易策略分析Channel-Reversion-Trading-Strategy-Analysis.md).
    Executable Pine defaults: Keltner ``ta.kc(close, 35, 1.5, true)``; long when
    ``close[1] < lower and close > lower``; short when ``close[1] > upper and close < upper``;
    stop at extended KC (mult 3), take profit at opposite band. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening (only when flat with nothing pending) is sized
    by the shared capital-fraction decision against the Runtime exposure snapshot
    (replaces Pine percent-of-equity sizing). The band stop/target levels are fixed at
    entry; a breach cancels open orders and closes reduce-only through a persistent latch
    until actually flat with nothing pending, with no entry on that path. An open position
    without recorded bracket levels (e.g. after a restart) cannot be protected by the
    entry-bar bands and is closed through the same latch.

    Changelog:
    - 2026-08-21: Bracket exits use bar high/low (Pine ``strategy.exit`` stop/limit touch),
      not close-only.
    - 2026-09-26: Strategy Refactor V3 managed sizing, exit latch, restart protection.
    """

    def __init__(self, config: KeltnerReversionBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_kc_multiplier < 0.1 or config.stop_kc_multiplier <= config.kc_multiplier:
            raise ValueError("stop_kc_multiplier must be >= 0.1 and exceed kc_multiplier")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.kc_length)
        self._atr = WilderAtr(length)
        self._ema: float | None = None
        self._ema_count = 0
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._take_profit_price: float | None = None
        self._stop_price: float | None = None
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
        bands = self._advance(bar, trade=True)
        if bands is None:
            return

        close = bands["close"]
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_hit(high, low, is_long=is_long)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        if is_long or is_short:
            return

        long_sig = (
            self.config.allow_long
            and bands["prev_close"] < bands["prev_lower"]
            and close > bands["lower"]
        )
        short_sig = (
            self.config.allow_short
            and bands["prev_close"] > bands["prev_upper"]
            and close < bands["upper"]
        )
        if long_sig:
            self._open(
                OrderSide.BUY,
                close,
                take_profit=bands["upper"],
                stop_loss=bands["lower_sl"],
            )
        elif short_sig:
            self._open(
                OrderSide.SELL,
                close,
                take_profit=bands["lower"],
                stop_loss=bands["upper_sl"],
            )

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower

        length = int(self.config.kc_length)
        self._ema_count += 1
        if self._ema is None:
            self._ema = close
        else:
            alpha = 2.0 / (length + 1.0)
            self._ema = close * alpha + self._ema * (1.0 - alpha)
        self._atr.update(high, low, close)
        if self._ema_count < length or self._atr.value is None or self._atr.value <= 0.0:
            self._remember(close, None, None)
            return None

        atr_val = float(self._atr.value)
        mid = self._ema
        upper = mid + atr_val * float(self.config.kc_multiplier)
        lower = mid - atr_val * float(self.config.kc_multiplier)
        upper_sl = mid + atr_val * float(self.config.stop_kc_multiplier)
        lower_sl = mid - atr_val * float(self.config.stop_kc_multiplier)
        snapshot = {
            "close": close,
            "upper": upper,
            "lower": lower,
            "upper_sl": upper_sl,
            "lower_sl": lower_sl,
            "prev_close": prev_close if prev_close is not None else close,
            "prev_upper": prev_upper if prev_upper is not None else upper,
            "prev_lower": prev_lower if prev_lower is not None else lower,
        }
        self._remember(close, upper, lower)
        if not trade:
            return None
        return snapshot

    def _remember(self, close: float, upper: float | None, lower: float | None) -> None:
        self._prev_close = close
        if upper is not None:
            self._prev_upper = upper
        if lower is not None:
            self._prev_lower = lower

    def _open(
        self,
        side: OrderSide,
        price: float,
        *,
        take_profit: float,
        stop_loss: float,
    ) -> None:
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
        self._take_profit_price = take_profit
        self._stop_price = stop_loss

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._take_profit_price is None or self._stop_price is None:
            # Open position without recorded bracket levels: close rather than hold unprotected.
            return True
        if is_long:
            return high >= self._take_profit_price or low <= self._stop_price
        return low <= self._take_profit_price or high >= self._stop_price

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._take_profit_price = None
        self._stop_price = None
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

    def on_reset(self) -> None:
        self._atr.reset()
        self._ema = None
        self._ema_count = 0
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._take_profit_price = None
        self._stop_price = None
        self._exit_pending = False
