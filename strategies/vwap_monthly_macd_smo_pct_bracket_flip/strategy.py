from __future__ import annotations

from datetime import datetime, timedelta, timezone
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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


STRATEGY_SLUG = "vwap-monthly-macd-smo-pct-bracket-flip"


class VwapMonthlyMacdSmoPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    smo_long_length: PositiveInt = 22
    smo_short_length: PositiveInt = 6
    smo_signal_length: PositiveInt = 5
    take_profit_long_pct: PositiveFloat = 0.085
    stop_loss_long_pct: PositiveFloat = 0.03
    take_profit_short_pct: PositiveFloat = 0.05
    stop_loss_short_pct: PositiveFloat = 0.025
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class _TsiStream:
    def __init__(self, long_length: int, short_length: int) -> None:
        self._prev_src: float | None = None
        self._pc_ema = ExponentialMovingAverage(long_length)
        self._pc_double = ExponentialMovingAverage(short_length)
        self._apc_ema = ExponentialMovingAverage(long_length)
        self._apc_double = ExponentialMovingAverage(short_length)

    def update(self, src: float) -> float | None:
        if self._prev_src is None:
            self._prev_src = src
            return None
        pc = src - self._prev_src
        apc = abs(pc)
        self._prev_src = src
        self._pc_ema.update_raw(pc)
        self._apc_ema.update_raw(apc)
        if not self._pc_ema.initialized or not self._apc_ema.initialized:
            return None
        self._pc_double.update_raw(float(self._pc_ema.value))
        self._apc_double.update_raw(float(self._apc_ema.value))
        if not self._pc_double.initialized or not self._apc_double.initialized:
            return None
        denom = float(self._apc_double.value)
        if denom == 0.0:
            return 0.0
        return 100.0 * float(self._pc_double.value) / denom


class VwapMonthlyMacdSmoPctBracketFlip(Strategy):
    """Monthly VWAP trend with MACD histogram slope and SMO oscillator entries.

    FMZ index 5781 (黄金VWAP-MACD-SMO交易策略Gold-VWAP-MACD-SMO-Trading-Strategy.md).
    Long when close>monthly VWAP (low source), MACD hist rising, SMO osc>0; short mirror.
    Percent brackets from Pine tplong/sllong/tpshort/slshort. Source ``period: 4h`` →
    ``4-HOUR-LAST-EXTERNAL``.

    V3: ``order_fraction`` of initial capital x leverage under the Runtime exposure
    cap; reversals (and entries on a take-profit bar) close reduce-only first and open
    once flat; the stop latches reduce-only closes and is rebuilt from the actual
    average fill after a restart.
    """

    def __init__(self, config: VwapMonthlyMacdSmoPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_long_pct < 1.0:
            raise ValueError("stop_loss_long_pct must be in [0.001, 1.0)")
        if not 0.001 <= config.stop_loss_short_pct < 1.0:
            raise ValueError("stop_loss_short_pct must be in [0.001, 1.0)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.macd_fast))
        self._slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._tsi = _TsiStream(int(config.smo_long_length), int(config.smo_short_length))
        self._smo_signal = ExponentialMovingAverage(int(config.smo_signal_length))
        self._month_key: tuple[int, int] | None = None
        self._sum_source = 0.0
        self._sum_vol = 0.0
        self._vwap_monthly = 0.0
        self._prev_hist: float | None = None
        self._anchor = 0.0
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
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._guard(bar):
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            side = None
        if (is_long or is_short) and self._take_profit_hit(bar, is_long=is_long):
            self._clear_bracket()
            if long_sig:
                side = OrderSide.BUY
            elif short_sig:
                side = OrderSide.SELL
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        if is_long or is_short:
            self._reverse(side, close)
            return
        self._open(side, close)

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

    def _stop_pct(self, is_long: bool) -> float:
        fraction = self.config.stop_loss_long_pct if is_long else self.config.stop_loss_short_pct
        return float(fraction) * 100.0

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source percent stop from the entry signal close; after a restart it is rebuilt
        from the actual average fill, and a position without a record exits."""
        if self._anchor <= 0.0:
            entry = self._avg_entry()
            if entry is None:
                return True
            self._anchor = entry
        pct = self._stop_pct(is_long)
        if is_long:
            return bar.low.as_double() * 100.0 <= self._anchor * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= self._anchor * (100.0 + pct)

    def _take_profit_hit(self, bar: Bar, *, is_long: bool) -> bool:
        if self._anchor <= 0.0:
            return False
        if is_long:
            pct = float(self.config.take_profit_long_pct) * 100.0
            return bar.high.as_double() * 100.0 >= self._anchor * (100.0 + pct)
        pct = float(self.config.take_profit_short_pct) * 100.0
        return bar.low.as_double() * 100.0 <= self._anchor * (100.0 - pct)

    def _month_of(self, bar: Bar) -> tuple[int, int]:
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return dt.year, dt.month

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        month = self._month_of(bar)
        if self._month_key != month:
            self._month_key = month
            self._sum_source = low * volume
            self._sum_vol = volume
        else:
            self._sum_source += low * volume
            self._sum_vol += volume
        if self._sum_vol > 0.0:
            self._vwap_monthly = self._sum_source / self._sum_vol

        self._fast.update_raw(close)
        self._slow.update_raw(close)
        long_sig = short_sig = False
        if self._fast.initialized and self._slow.initialized:
            macd = float(self._fast.value) - float(self._slow.value)
            self._macd_signal.update_raw(macd)
            if self._macd_signal.initialized:
                hist = macd - float(self._macd_signal.value)
                tsi = self._tsi.update(close)
                osc = None
                if tsi is not None:
                    self._smo_signal.update_raw(tsi)
                    if self._smo_signal.initialized:
                        osc = tsi - float(self._smo_signal.value)
                if osc is not None and self._prev_hist is not None and self._sum_vol > 0.0:
                    long_sig = (
                        close > self._vwap_monthly
                        and hist > self._prev_hist
                        and osc > 0.0
                    )
                    short_sig = (
                        close < self._vwap_monthly
                        and hist < self._prev_hist
                        and osc < 0.0
                    )
                self._prev_hist = hist
        return long_sig, short_sig

    def _clear_bracket(self) -> None:
        self._anchor = 0.0

    def _on_flat(self) -> None:
        self._clear_bracket()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        """Submit one opening market order sized by the shared V3 contract.

        Bracket levels anchor on the signal close, as in the source.
        """
        quantity = self._qty(price)
        if quantity is None:
            return
        self._anchor = price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only first; open the new side once flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._macd_signal.reset()
        self._tsi = _TsiStream(int(self.config.smo_long_length), int(self.config.smo_short_length))
        self._smo_signal.reset()
        self._month_key = None
        self._sum_source = 0.0
        self._sum_vol = 0.0
        self._vwap_monthly = 0.0
        self._prev_hist = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
