from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "keltner-cci-rsi-trend-flip"


def _close_cci(closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    window = list(closes)[-length:]
    sma = sum(window) / length
    mad = sum(abs(v - sma) for v in window) / length
    if mad <= 0.0:
        return 0.0
    return (window[-1] - sma) / (0.015 * mad)


class KeltnerCciRsiTrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Source inputs plus managed sizing and an added percent loss exit.

    ``initial_capital * leverage * order_fraction`` replaces the legacy 30%
    ``notional_fraction`` of account balance.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    allow_long: bool = True
    allow_short: bool = True
    ma_type: str = "OFF"
    trend_filter_method: str = "OFF"
    ma_length: PositiveInt = 14
    keltner_length: PositiveInt = 30
    keltner_multiplier: PositiveFloat = 0.7
    cci_length: PositiveInt = 5
    cci_overbought: float = 75.0
    cci_oversold: float = -75.0
    rsi_period: PositiveInt = 30
    rsi_overbought: float = 60.0
    rsi_oversold: float = 60.0
    volume_multiplier: float = 0.0
    volume_ma_length: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class KeltnerCciRsiTrendFlip(Strategy):
    """Keltner band breach with CCI/RSI/volume filters; CCI-zero exit flip entries.

    FMZ index 3593 (Trend-Filter-Quantitative-Strategy-Based-on-Keltner-Channels-and-CCI-Indicator.md).
    Pine defaults keep MA/trend filters OFF. Long when ``cci < oversold``, ``low`` below
    lower Keltner, ``rsi < rsiOversold``, volume filter; short symmetric on upper band.
    ``strategy.close`` long when ``cci > 0``, short when ``cci < 0``; entries can flip.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; close-sourced CCI matches Pine.

    Changelog 2026-08-17: initial port; SMMA/CMA/TMA trend MA types omitted when OFF.
    Changelog 2026-08-17: ATR/RSI use Wilder; CCI-zero exits ignore pending.
    Strategy Refactor V3: managed sizing; flips close reduce-only first and
    open only once flat with no pending orders; an added ``stop_loss_pct`` stop
    from the actual average fill latches a reduce-only exit until flat.
    """

    def __init__(self, config: KeltnerCciRsiTrendFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        kc_len = int(config.keltner_length)
        self._typical_prices: deque[float] = deque(maxlen=kc_len + 2)
        self._closes: deque[float] = deque(maxlen=max(kc_len, int(config.cci_length)) + 2)
        self._volumes: deque[float] = deque(maxlen=int(config.volume_ma_length) + 2)
        self._atr = AverageTrueRange(kc_len, ma_type=MovingAverageType.WILDER)
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._trend_ma = SimpleMovingAverage(int(config.ma_length))
        self._exit_pending = False
        self._pending_reversal: OrderSide | None = None
        self._last_close: float | None = None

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
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        # Risk exit runs before signal readiness and pending-order checks.
        if self._exit_pending or self._stop_breached(
            bar.high.as_double(), bar.low.as_double(), side,
        ):
            self._latch_risk_exit(side)
            return
        if side != 0:
            self._pending_reversal = None
        if signals is None:
            return

        long_sig, short_sig, close_long, close_short = signals
        if not self._has_pending():
            entry = None
            if long_sig and side != 1:
                entry = OrderSide.BUY
            elif short_sig and side != -1:
                entry = OrderSide.SELL
            if entry is not None:
                if side != 0:
                    # Close-then-open flip: the opening is sized only once flat.
                    self._pending_reversal = entry
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    return
                self._enter(entry, close)
                return

        if side == 1 and close_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif side == -1 and close_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        """Open the pending flip once the reduce-only close left the account flat."""
        side = self._pending_reversal
        if side is None or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(side, self._last_close)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _stop_breached(self, high: float, low: float, side: int) -> bool:
        """Return whether the completed bar traded through the stop from the actual fill."""
        if side == 0:
            return False
        entry = self._average_entry()
        if entry is None:
            # Position reported without an average entry: fail safe to exit.
            return True
        pct = float(self.config.stop_loss_pct)
        if side == 1:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_risk_exit(self, side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        typical = (high + low + close) / 3.0

        self._typical_prices.append(typical)
        self._closes.append(close)
        self._volumes.append(volume)
        self._atr.update_raw(high, low, close)
        self._rsi.update_raw(close)
        if self.config.ma_type != "OFF":
            self._trend_ma.update_raw(close)

        kc_len = int(self.config.keltner_length)
        cci_len = int(self.config.cci_length)
        vol_len = int(self.config.volume_ma_length)

        if (
            len(self._typical_prices) < kc_len
            or not self._atr.initialized
            or not self._rsi.initialized
            or len(self._closes) < cci_len
            or len(self._volumes) < vol_len
        ):
            return None

        tp_window = list(self._typical_prices)[-kc_len:]
        middle = sum(tp_window) / kc_len
        atr_range = float(self.config.keltner_multiplier) * float(self._atr.value)
        upper_channel = middle + atr_range
        lower_channel = middle - atr_range
        cci = _close_cci(self._closes, cci_len)
        if cci is None:
            return None

        rsi = float(self._rsi.value)
        vol_ma = sum(list(self._volumes)[-vol_len:]) / vol_len
        vol_ok = volume > vol_ma * float(self.config.volume_multiplier)

        ma_value = float(self._trend_ma.value) if self.config.ma_type != "OFF" else close
        trend_long = self._trend_allows_long(close, ma_value)
        trend_short = self._trend_allows_short(close, ma_value)

        long_condition = (
            self.config.allow_long
            and trend_long
            and cci < float(self.config.cci_oversold)
            and low < lower_channel
            and rsi < float(self.config.rsi_oversold)
            and vol_ok
        )
        short_condition = (
            self.config.allow_short
            and trend_short
            and cci > float(self.config.cci_overbought)
            and high > upper_channel
            and rsi > float(self.config.rsi_overbought)
            and vol_ok
        )

        if not trade:
            return None
        return long_condition, short_condition, cci > 0.0, cci < 0.0

    def _trend_allows_long(self, close: float, ma_value: float) -> bool:
        method = self.config.trend_filter_method
        if method == "OFF" or self.config.ma_type == "OFF":
            return True
        if method == "Normal":
            return close > ma_value
        return close < ma_value

    def _trend_allows_short(self, close: float, ma_value: float) -> bool:
        method = self.config.trend_filter_method
        if method == "OFF" or self.config.ma_type == "OFF":
            return True
        if method == "Normal":
            return close < ma_value
        return close > ma_value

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
                    reduce_only=False,
                ),
            )

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._typical_prices.clear()
        self._closes.clear()
        self._volumes.clear()
        self._atr.reset()
        self._rsi.reset()
        self._trend_ma.reset()
        self._exit_pending = False
        self._pending_reversal = None
        self._last_close = None
