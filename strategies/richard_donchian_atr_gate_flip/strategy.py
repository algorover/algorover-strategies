from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "richard-donchian-atr-gate-flip"


class RichardDonchianAtrGateFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 20
    stop_atr_mult: PositiveFloat = 4.0
    atr_length: PositiveInt = 20
    ema_atr_length: PositiveInt = 20
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RichardDonchianAtrGateFlip(Strategy):
    """One-position Donchian close breakout with ATR-EMA stop and half-channel exit.

    FMZ index 4937 (Richards-Turtle-Trading-Strategy.md). Executable Pine: enter long when
    ``close > highest(close[1], 20)`` and short when ``close < lowest(close[1], 20)`` while
    ``traded == false``; exit long on ``close < stoploss`` or ``close < lowest(close[1], 10)``
    (short mirrored). ``stoploss = round(close - 4 * ema(atr(20), 20))`` for both sides per
    source. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Not a near-dupe of existing
    ``turtle_*`` packages: those flip on Donchian high/low without the one-trade gate or
    ATR-EMA stop.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. Openings are sized by the shared
      capital-fraction decision against the Runtime exposure snapshot (legacy
      ``notional_fraction`` 0.3 = ``leverage`` x ``order_fraction``). The ATR-EMA stop
      is kept; a breach cancels open orders and closes reduce-only through a persistent
      latch until flat with nothing pending. After a restart the one-trade gate and
      stop are rebuilt from the actual average entry price and the current ATR-EMA, or
      the position is closed through the latch when they are unavailable.
    """

    def __init__(self, config: RichardDonchianAtrGateFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_atr_mult < 0.1:
            raise ValueError("stop_atr_mult must be >= 0.1")
        length = int(config.channel_length)
        half = max(1, length // 2)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prior_closes: deque[float] = deque(maxlen=length)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._ema_atr = ExponentialMovingAverage(int(config.ema_atr_length))
        self._half_len = half
        self._traded = False
        self._side: str | None = None
        self._vol_stop = 0.0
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
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if in_position and not self._traded and not self._exit_pending:
            # Restart without the in-memory gate: rebuild it or exit rather than hold unprotected.
            if not self._restore_gate(signals, is_long=is_long):
                self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
        if signals is None or self._has_pending():
            return

        if self._traded and self._side == "long":
            if close < self._vol_stop:
                self._stop_exit(in_position)
                return
            if close < signals["half_low"]:
                self.close_all_positions(trade_id, reduce_only=True)
                self._reset_gate()
                return
        elif self._traded and self._side == "short":
            if close > self._vol_stop:
                self._stop_exit(in_position)
                return
            if close > signals["half_high"]:
                self.close_all_positions(trade_id, reduce_only=True)
                self._reset_gate()
                return

        if not self._traded and signals["buy"]:
            self._enter(OrderSide.BUY, close)
            self._traded = True
            self._side = "long"
            self._vol_stop = round(close - float(self.config.stop_atr_mult) * signals["ema_atr"])
        elif not self._traded and signals["sell"]:
            self._enter(OrderSide.SELL, close)
            self._traded = True
            self._side = "short"
            self._vol_stop = round(close - float(self.config.stop_atr_mult) * signals["ema_atr"])

    def _stop_exit(self, in_position: bool) -> None:
        self._reset_gate()
        self._latch_exit(in_position)

    def _restore_gate(self, signals: dict[str, float | bool] | None, *, is_long: bool) -> bool:
        """Rebuild the one-trade gate and source stop from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or signals is None:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._traded = True
        self._side = "long" if is_long else "short"
        self._vol_stop = round(entry - float(self.config.stop_atr_mult) * signals["ema_atr"])
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry happens on this path.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._reset_gate()
        return False

    def _reset_gate(self) -> None:
        self._traded = False
        self._side = None
        self._vol_stop = 0.0
        self._exit_pending = False

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prior = list(self._prior_closes)
        length = int(self.config.channel_length)
        self._atr.update_raw(high, low, close)
        if len(prior) < length or not self._atr.initialized:
            self._prior_closes.append(close)
            return None
        self._ema_atr.update_raw(float(self._atr.value))
        if not self._ema_atr.initialized:
            self._prior_closes.append(close)
            return None

        channel_high = max(prior[-length:])
        channel_low = min(prior[-length:])
        half_high = max(prior[-self._half_len :])
        half_low = min(prior[-self._half_len :])
        ema_atr = float(self._ema_atr.value)
        buy = sell = False
        if trade:
            buy = close > channel_high
            sell = close < channel_low
        self._prior_closes.append(close)
        if not trade:
            return None
        return {
            "buy": buy,
            "sell": sell,
            "half_high": half_high,
            "half_low": half_low,
            "ema_atr": ema_atr,
        }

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prior_closes.clear()
        self._traded = False
        self._side = None
        self._vol_stop = 0.0
        self._exit_pending = False
