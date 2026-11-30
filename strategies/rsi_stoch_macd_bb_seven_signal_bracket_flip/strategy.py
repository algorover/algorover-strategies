from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-stoch-macd-bb-seven-signal-bracket-flip"


class RsiStochMacdBbSevenSignalBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 42
    bb_length: PositiveInt = 60
    bb_multiplier: PositiveFloat = 2.0
    macd_fast: PositiveInt = 36
    macd_slow: PositiveInt = 78
    macd_signal: PositiveInt = 27
    stoch_length: PositiveInt = 42
    stoch_smooth_k: PositiveInt = 9
    volume_ma_length: PositiveInt = 3
    take_profit_pct: PositiveFloat = 0.0014
    stop_loss_pct: PositiveFloat = 0.0025
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiStochMacdBbSevenSignalBracketFlip(Strategy):
    """Seven-indicator oversold/overbought OR entries with percent brackets.

    FMZ index 4011 (Super-Indicator-7-in-1-Strategy.md). Any min/normal/max/consensus
    buy or sell bundle from RSI, stochastic, Bollinger, MACD sign, and volume filter
    triggers entry; TP 0.14% / SL 0.25% brackets at entry. Source ``period: 3h``
    unsupported on Binance → ``1-HOUR-LAST-EXTERNAL``; bar-count lengths rescaled ×3
    (180m→60m) to preserve lookback windows. SMA/EMA plot-only legs omitted from gates.
    2026-08-18: consensus bundle requires 4-of-5 votes (Pine buy_condition/sell_condition).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The source
    TP/SL brackets (fractions 0.0014 / 0.0025) are measured from the actual average fill
    (``avg_px_open``) instead of the signal close, so they survive a restart; a position
    without a strategy record is closed. A bracket exit latches: cancel open orders and
    close reduce-only until actually flat with nothing pending, with no entry on that
    path.
    """

    def __init__(self, config: RsiStochMacdBbSevenSignalBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct (fraction) must be at least 0.0001 and below 1")
        if not 0.0001 <= config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct (fraction) must be at least 0.0001 and below 1")
        cap = max(int(config.bb_length), int(config.stoch_length), int(config.macd_slow)) + 10
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._closes: deque[float] = deque(maxlen=cap)
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._volumes: deque[float] = deque(maxlen=cap)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._bracket_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        if self._has_pending():
            return
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not all(x.initialized for x in (self._rsi, self._macd_fast, self._macd_slow)):
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None

        bb_len = int(self.config.bb_length)
        stoch_len = int(self.config.stoch_length)
        vol_len = int(self.config.volume_ma_length)
        if len(self._closes) < bb_len or len(self._highs) < stoch_len:
            return None

        closes = list(self._closes)
        basis = sum(closes[-bb_len:]) / bb_len
        dev = sqrt(sum((x - basis) ** 2 for x in closes[-bb_len:]) / bb_len)
        upper = basis + float(self.config.bb_multiplier) * dev
        lower = basis - float(self.config.bb_multiplier) * dev
        highs = list(self._highs)[-stoch_len:]
        lows = list(self._lows)[-stoch_len:]
        hi, lo = max(highs), min(lows)
        stoch = 50.0 if hi == lo else 100.0 * (close - lo) / (hi - lo)
        vol_ma = sum(list(self._volumes)[-vol_len:]) / vol_len if len(self._volumes) >= vol_len else 0.0
        volume_ok = volume >= vol_ma

        rsi_val = float(self._rsi.value) * 100.0
        min_buy = 30.0 < rsi_val < 33.0 and 20.0 < stoch < 22.0 and low < lower and macd_line < 0.0 and volume_ok
        min_sell = 63.0 < rsi_val < 70.0 and 72.0 < stoch < 80.0 and high > upper and macd_line > 0.0 and volume_ok
        buy = rsi_val < 30.0 and stoch < 20.0 and low < lower and macd_line < 0.0 and volume_ok
        sell = rsi_val > 70.0 and stoch > 80.0 and high > upper and macd_line > 0.0 and volume_ok
        max_buy = rsi_val < 27.0 and stoch < 18.0 and low < lower and macd_line < 0.0 and volume_ok
        max_sell = rsi_val > 77.0 and stoch > 80.0 and high > upper and macd_line > 0.0 and volume_ok
        buy_votes = sum(
            [
                int(rsi_val < 30.0),
                int(stoch < 20.0),
                int(macd_line < 0.0),
                int(low < lower),
                int(volume_ok),
            ]
        )
        sell_votes = sum(
            [
                int(rsi_val > 70.0),
                int(stoch > 80.0),
                int(macd_line > 0.0),
                int(high > upper),
                int(volume_ok),
            ]
        )
        buy_cond = buy_votes == 4
        sell_cond = sell_votes == 4
        result = {
            "long": min_buy or buy or max_buy or buy_cond,
            "short": min_sell or sell or max_sell or sell_cond,
        }
        if not trade:
            return result
        return result

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source TP/SL fractions from the actual average fill (restart-safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if is_long:
            return low <= entry * (1.0 - sl) or high >= entry * (1.0 + tp)
        return high >= entry * (1.0 + sl) or low <= entry * (1.0 - tp)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._exit_pending = False
        self._deferred_entry = None
