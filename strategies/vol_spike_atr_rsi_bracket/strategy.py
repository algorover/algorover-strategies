from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vol-spike-atr-rsi-bracket"


class VolSpikeAtrRsiBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bars_back: PositiveInt = 7
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 2.5
    rsi_period: PositiveInt = 14
    rsi_upper: PositiveInt = 80
    rsi_lower: PositiveInt = 20
    tp_multiplier: PositiveFloat = 1.0
    max_wick_ratio: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class VolSpikeAtrRsiBracket(Strategy):
    """Volume spike with ATR-band brackets and RSI filter.

    FMZ index 3660 (基于量价关系的多指标波动率突破交易系统-Multi-Indicator-Volatility-Breakout-Trading-System-Based-on-Volume-Price-Relationship.md).
  Executable Pine: enter long on vol spike + RSI band + bullish body with upper-wick cap;
    short symmetric. Stop at ATR band edge; TP = entry + tpMultiplier * (band distance).
    Source TF 1h on 1-HOUR bars.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    ATR-band stop recorded at entry is the loss exit: a hit, or a position with no
    recorded stop (e.g. after a restart, since the entry ATR band cannot be rebuilt),
    cancels orders and latches reduce-only closes until flat with nothing pending. An
    entry signal on a take-profit bar opens only in ``on_position_closed`` once flat with
    no pending orders. The RSI band compares Nautilus RSI (0-1 scale) with the 0-100
    ``rsi_upper``/``rsi_lower`` thresholds exactly as before (owner decision; unchanged).
    """

    def __init__(self, config: VolSpikeAtrRsiBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.atr_multiplier < 0.01:
            raise ValueError("atr_multiplier must be >= 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._volume_history: deque[float] = deque(maxlen=int(config.bars_back))
        self._bar_index = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple | None = None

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
        entry_side = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short

        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._stop_price = self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        closing = False
        if in_position:
            if is_long:
                tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
            else:
                tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
            if tp_hit:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._take_profit_price = 0.0
                closing = True
                in_position = False

        if entry_side is not None and not in_position:
            upper, lower = self._bands(bar)
            if entry_side == OrderSide.BUY:
                args = (OrderSide.BUY, close, lower,
                        close + float(self.config.tp_multiplier) * (upper - close))
            else:
                args = (OrderSide.SELL, close, upper,
                        close - float(self.config.tp_multiplier) * (close - lower))
            if closing:
                # The take-profit close is still pending; open only once actually flat.
                self._deferred_entry = args
                return
            self._enter(*args)

    def _bands(self, bar: Bar) -> tuple[float, float]:
        close = bar.close.as_double()
        scaled = float(self._atr.value) * float(self.config.atr_multiplier)
        return close + scaled, close - scaled

    def _advance(self, bar: Bar, trade: bool) -> OrderSide | None:
        self._bar_index += 1
        self._atr.handle_bar(bar)
        close = bar.close.as_double()
        self._rsi.update_raw(close)

        volume = bar.volume.as_double()
        vol_sum = sum(self._volume_history) if self._volume_history else None
        vol_spike = (
            vol_sum is not None
            and self._bar_index > int(self.config.bars_back)
            and volume > vol_sum
        )
        self._volume_history.append(volume)

        if not trade or not self._atr.initialized or not self._rsi.initialized:
            return None

        rsi_val = float(self._rsi.value)
        rsi_ok = rsi_val < float(self.config.rsi_upper) and rsi_val > float(self.config.rsi_lower)
        if not vol_spike or not rsi_ok:
            return None

        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        body = abs(close - open_px)
        if body <= 0.0:
            body = 0.0001
        long_wick = (high - close) / body
        short_wick = (close - low) / body
        max_wick = float(self.config.max_wick_ratio)

        if close > open_px and long_wick <= max_wick:
            return OrderSide.BUY
        if close < open_px and short_wick <= max_wick:
            return OrderSide.SELL
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._stop_price = stop
        self._take_profit_price = take_profit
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """ATR-band stop recorded at entry; no record (e.g. restart) exits."""
        if self._stop_price <= 0.0:
            return True
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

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

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        args = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*args)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr.reset()
        self._rsi.reset()
        self._volume_history.clear()
        self._bar_index = 0
        self._stop_price = self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
