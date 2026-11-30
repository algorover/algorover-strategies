from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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


STRATEGY_SLUG = "vwap-gkv-adaptive-band-long"


def _pine_stdev(values: deque[float]) -> float | None:
    if len(values) < 2:
        return None
    items = list(values)
    mean = sum(items) / len(items)
    variance = sum((x - mean) ** 2 for x in items) / len(items)
    return variance**0.5


class VwapGkvAdaptiveBandLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    volatility_length: PositiveInt = 25
    vwap_length: PositiveInt = 14
    vol_multiplier: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class VwapGkvAdaptiveBandLong(Strategy):
    """VWAP bands with Garman-Klass volatility adaptive width long.

    FMZ index 5216 (Adaptive-VWAP-Bands-with-Garman-Klass-Volatility-Dynamic-Tracking-Strategy.md).
    Pine ``ta.vwma`` center, close stdev bands scaled by GKV/SMA(GKV); long above
    upper band, flat below lower band. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. V3: ``order_fraction`` of initial capital x leverage under
    the Runtime exposure cap; an added ``stop_loss_pct`` from the actual average fill
    latches reduce-only closes.
    """

    def __init__(self, config: VwapGkvAdaptiveBandLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100.0)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.volatility_length)
        vwap_len = int(config.vwap_length)
        self._ohlc: deque[tuple[float, float, float, float]] = deque(maxlen=length + 2)
        self._closes: deque[float] = deque(maxlen=vwap_len)
        self._volumes: deque[float] = deque(maxlen=vwap_len)
        self._gkv_history: deque[float] = deque(maxlen=length)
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
        pending = self._has_pending()
        upper, lower = self._advance(bar, trade=not pending)
        if self._guard(bar) or pending or upper is None or lower is None:
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and close < lower:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not is_long and close > upper:
            self._open(OrderSide.BUY, close)

    def _guard(self, bar: Bar) -> bool:
        """V3 exit latch and loss exit; True means the bar is consumed by the exit path."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return True
        if (is_long or is_short) and self._stop_hit(bar, is_long=is_long):
            self._latch_exit(True)
            return True
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float | None, float | None]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._ohlc.append((open_, high, low, close))
        self._closes.append(close)
        self._volumes.append(volume)

        length = int(self.config.volatility_length)
        vwap_len = int(self.config.vwap_length)
        if len(self._ohlc) < length or len(self._closes) < vwap_len:
            return None, None

        sum_gkv = 0.0
        items = list(self._ohlc)[-length:]
        for open_i, high_i, low_i, close_i in items:
            if low_i <= 0.0 or open_i <= 0.0:
                continue
            term1 = 0.5 * (math.log(high_i / low_i) ** 2)
            term2 = (2.0 * math.log(2.0) - 1.0) * (math.log(close_i / open_i) ** 2)
            sum_gkv += term1 - term2
        gcv = math.sqrt(sum_gkv / length)
        self._gkv_history.append(gcv)
        if len(self._gkv_history) < length:
            return None, None

        closes = deque(list(self._closes)[-vwap_len:], maxlen=vwap_len)
        volumes = deque(list(self._volumes)[-vwap_len:], maxlen=vwap_len)
        vol_sum = sum(volumes)
        if vol_sum <= 0.0:
            return None, None
        vwap = sum(c * v for c, v in zip(closes, volumes, strict=True)) / vol_sum
        stdev = _pine_stdev(closes)
        if stdev is None:
            return None, None
        gkv_sma = sum(self._gkv_history) / len(self._gkv_history)
        if gkv_sma <= 0.0:
            return None, None
        multiplier = (gcv / gkv_sma) * float(self.config.vol_multiplier)
        upper = vwap + stdev * multiplier
        lower = vwap - stdev * multiplier
        if not trade:
            return None, None
        return upper, lower

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        """Submit one opening market order sized by the shared V3 contract."""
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
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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
        """Actual average fill of the open strategy position (None without a record)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state).

        A net position without a strategy position record exits rather than stay unprotected.
        """
        entry = self._avg_entry()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ohlc.clear()
        self._closes.clear()
        self._volumes.clear()
        self._gkv_history.clear()
