from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BosVolumeConfirmBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    swing_length: PositiveInt = 20
    volume_multiplier: PositiveFloat = 1.1
    volume_sma_length: PositiveInt = 10
    take_profit_pct: PositiveFloat = 0.02
    stop_loss_pct: PositiveFloat = 0.15
    confirmation_bars: PositiveInt = 2
    warmup_days: PositiveInt = 60


class BosVolumeConfirmBracketFlip(Strategy):
    """Swing BOS with volume confirmation counters and percent brackets.

    FMZ index 5120 (突破结构与成交量确认的多重条件智能交易策略-Break-of-Structure-with-Volume-Confirmation-Multi-Condition-Intelligent-Trading-Strategy.md).
    Pine uses ``ta.highest/lowest(...)[1]`` swing levels, volume above SMA×multiplier,
    consecutive confirmation bars, then fixed percent TP/SL from entry close. Source
    ``period: 1d`` maps to ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-20: initial port.
    """

    def __init__(self, config: BosVolumeConfirmBracketFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.swing_length)
        vol_len = int(config.volume_sma_length)
        self._highs: deque[float] = deque(maxlen=length + 1)
        self._lows: deque[float] = deque(maxlen=length + 1)
        self._volumes: deque[float] = deque(maxlen=vol_len)
        self._bullish_count = 0
        self._bearish_count = 0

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
        if signals is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        entry_price = self._average_entry_price()
        if is_long and entry_price is not None:
            tp = entry_price * (1.0 + float(self.config.take_profit_pct))
            sl = entry_price * (1.0 - float(self.config.stop_loss_pct))
            if high >= tp or low <= sl:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        if is_short and entry_price is not None:
            tp = entry_price * (1.0 - float(self.config.take_profit_pct))
            sl = entry_price * (1.0 + float(self.config.stop_loss_pct))
            if low <= tp or high >= sl:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        if self._has_pending():
            return

        if signals["bullish"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif signals["bearish"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = float(bar.volume)

        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        length = int(self.config.swing_length)
        if len(self._highs) <= length or len(self._volumes) < int(self.config.volume_sma_length):
            return None

        highs = list(self._highs)
        lows = list(self._lows)
        swing_high = max(highs[-length - 1 : -1])
        swing_low = min(lows[-length - 1 : -1])
        vol_sma = sum(self._volumes) / len(self._volumes)
        high_volume = volume > vol_sma * float(self.config.volume_multiplier)

        if close > swing_high and high_volume:
            self._bullish_count += 1
            self._bearish_count = 0
        elif close < swing_low and high_volume:
            self._bearish_count += 1
            self._bullish_count = 0
        else:
            self._bullish_count = 0
            self._bearish_count = 0

        if not trade:
            return None
        confirm = int(self.config.confirmation_bars)
        return {
            "bullish": self._bullish_count >= confirm,
            "bearish": self._bearish_count >= confirm,
        }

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
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=multiplier,
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bos-volume-confirm-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bos-volume-confirm-bracket-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._bullish_count = 0
        self._bearish_count = 0
