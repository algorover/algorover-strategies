from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "multi-sma-rsi-volume-momentum-long"
MIN_STOP_LOSS_PCT = 0.1


class MultiSmaRsiVolumeMomentumLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma20_length: PositiveInt = 20
    sma50_length: PositiveInt = 50
    sma150_length: PositiveInt = 150
    sma200_length: PositiveInt = 200
    volume_ma_length: PositiveInt = 20
    rsi_length: PositiveInt = 14
    rsi_sma_length: PositiveInt = 14
    sma_check_length: PositiveInt = 40
    required_rising_days: PositiveInt = 25
    rsi_entry_threshold: PositiveFloat = 55.0
    rsi_sma_threshold: PositiveFloat = 50.0
    buyer_days_threshold: PositiveInt = 4
    seller_days_threshold: PositiveInt = 5
    high_seller_volume_threshold: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiSmaRsiVolumeMomentumLong(Strategy):
    """SMA stack + RSI/volume momentum long with signal close.

    FMZ index 4204 (Multi-Moving-Average-Momentum-Trend-Following-Strategy.md).
    Long when close above SMA150 with buyer-day/volume/RSI filters, rising SMA50
    history, and bullish SMA stack; close on price below SMA150 with weakness
    filters per Pine ``strategy.close``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every long opening is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (long only, no
    adds). The SMA150 weakness close is a signal exit, not a loss bound; a percent
    stop from the actual average entry (``stop_loss_pct``) is checked on completed
    bars and latches: cancel open orders and keep closing reduce-only until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, percent stop and exit
    latch.
    """

    def __init__(self, config: MultiSmaRsiVolumeMomentumLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._sma20 = SimpleMovingAverage(int(config.sma20_length))
        self._sma50 = SimpleMovingAverage(int(config.sma50_length))
        self._sma150 = SimpleMovingAverage(int(config.sma150_length))
        self._sma200 = SimpleMovingAverage(int(config.sma200_length))
        self._volume_ma = SimpleMovingAverage(int(config.volume_ma_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._rsi_sma = SimpleMovingAverage(int(config.rsi_sma_length))
        check_len = int(config.sma_check_length)
        self._bar_hist: deque[tuple[float, float, float]] = deque(maxlen=10)
        self._sma50_hist: deque[float] = deque(maxlen=check_len + 2)
        self._close_sma150_hist: deque[tuple[float, float]] = deque(maxlen=check_len + 1)
        self._prev_rsi: float | None = None
        self._prev_sma150: float | None = None
        self._prev_sma200: float | None = None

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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        if signals["sell"] and is_long:
            # Buy requires close above SMA150 and sell close at/below it, so no same-bar re-entry.
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if signals["buy"] and not is_long and not is_short:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._sma20.update_raw(close)
        self._sma50.update_raw(close)
        self._sma150.update_raw(close)
        self._sma200.update_raw(close)
        self._volume_ma.update_raw(volume)
        self._rsi.update_raw(close)
        if not all(
            x.initialized
            for x in (self._sma20, self._sma50, self._sma150, self._sma200, self._volume_ma, self._rsi)
        ):
            return None
        rsi_val = float(self._rsi.value) * 100.0
        self._rsi_sma.update_raw(rsi_val)
        if not self._rsi_sma.initialized:
            return None
        sma50 = float(self._sma50.value)
        sma150 = float(self._sma150.value)
        sma200 = float(self._sma200.value)
        volume_ma = float(self._volume_ma.value)
        rsi_sma = float(self._rsi_sma.value)
        self._bar_hist.appendleft((open_px, close, volume))
        self._sma50_hist.appendleft(sma50)
        self._close_sma150_hist.appendleft((close, sma150))
        check_len = int(self.config.sma_check_length)
        buy_sig = sell_sig = False
        if trade and len(self._bar_hist) >= 10 and len(self._sma50_hist) >= check_len + 2:
            buyer_days = sum(1 for o, c, _ in self._bar_hist if c > o)
            high_volume_days = sum(
                1 for o, c, v in self._bar_hist if c > o and v > volume_ma
            )
            seller_days = sum(1 for o, c, _ in self._bar_hist if c < o)
            high_seller_volume_days = sum(
                1 for o, c, v in self._bar_hist if c < o and v > volume_ma
            )
            prev_rsi = self._prev_rsi if self._prev_rsi is not None else rsi_val
            rsi_condition = (rsi_val >= float(self.config.rsi_entry_threshold)) or (
                rsi_sma > float(self.config.rsi_sma_threshold) and rsi_val > prev_rsi
            )
            rising_days = sum(
                1
                for i in range(1, check_len + 1)
                if self._sma50_hist[i] > self._sma50_hist[i + 1]
            )
            sma50_rising = rising_days >= int(self.config.required_rising_days)
            price_above_sma150 = all(
                c >= s for c, s in list(self._close_sma150_hist)[1 : check_len + 1]
            )
            sma150_rising = self._prev_sma150 is not None and sma150 > self._prev_sma150
            sma200_rising = self._prev_sma200 is not None and sma200 > self._prev_sma200
            price_below_sma150 = close <= sma150
            buy_sig = (
                close > sma150
                and buyer_days > int(self.config.buyer_days_threshold)
                and high_volume_days >= 1
                and rsi_condition
                and sma50 > sma150
                and sma50_rising
                and sma150_rising
                and sma200_rising
                and price_above_sma150
            )
            sell_sig = price_below_sma150 and (
                sma50 < sma150
                or (
                    seller_days > int(self.config.seller_days_threshold)
                    and high_seller_volume_days >= int(self.config.high_seller_volume_threshold)
                )
            )
        self._prev_rsi = rsi_val
        self._prev_sma150 = sma150
        self._prev_sma200 = sma200
        if not trade:
            return None
        return {"buy": buy_sig, "sell": sell_sig}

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
                ),
            )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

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
        self._exit_pending = False
        self._deferred_entry = None
        for ma in (self._sma20, self._sma50, self._sma150, self._sma200, self._volume_ma, self._rsi_sma):
            ma.reset()
        self._rsi.reset()
        self._bar_hist.clear()
        self._sma50_hist.clear()
        self._close_sma150_hist.clear()
        self._prev_rsi = None
        self._prev_sma150 = None
        self._prev_sma200 = None
