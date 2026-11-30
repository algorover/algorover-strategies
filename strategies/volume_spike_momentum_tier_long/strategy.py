from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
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

STRATEGY_SLUG = "volume-spike-momentum-tier-long"


class VolumeSpikeMomentumTierLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    price_gain_pct: PositiveFloat = 5.0
    price_gain_lookback: PositiveInt = 5
    volume_lookback: PositiveInt = 20
    volume_spike_mult: PositiveFloat = 2.0
    momentum_sma_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    rsi_threshold: PositiveFloat = 55.0
    tp1_pct: PositiveFloat = 15.0
    tp2_pct: PositiveFloat = 25.0
    tp3_pct: PositiveFloat = 35.0
    tp1_close_pct: PositiveFloat = 30.0
    tp2_close_pct: PositiveFloat = 40.0
    tp3_close_pct: PositiveFloat = 30.0
    sl1_pct: PositiveFloat = 2.0
    sl2_pct: PositiveFloat = 5.0
    sl3_pct: PositiveFloat = 10.0
    sl1_close_pct: PositiveFloat = 30.0
    sl2_close_pct: PositiveFloat = 40.0
    sl3_close_pct: PositiveFloat = 30.0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 15.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VolumeSpikeMomentumTierLong(Strategy):
    """Volume spike, price gain, and RSI/SMA momentum long with tiered exits.

    FMZ index 4313 (Multi-Target-Intelligent-Volume-Momentum-Trading-Strategy.md).
    Pine long when volume > 2× SMA(volume,20), 5-bar gain >= 5%, close > SMA50 and
    RSI >= 55; staged take-profits at 15/25/35% and stop-losses at 2/5/10% with Pine
    close fractions. Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current equity, gross
    position and reserved opening orders). The source staged stop-loss tiers close 30/40/30
    percent of the remaining position and leave a residual open, so an added full loss exit
    closes everything reduce-only through a persistent latch when a completed bar breaches
    ``stop_loss_pct`` from the actual average fill (``avg_px_open``). After a restart the
    tier levels are rebuilt from ``avg_px_open``; a position without a strategy record is
    closed through the latch.
    """

    def __init__(self, config: VolumeSpikeMomentumTierLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        for tier in (config.sl1_pct, config.sl2_pct, config.sl3_pct):
            if not 0.1 <= tier < 100.0:
                raise ValueError("sl1_pct/sl2_pct/sl3_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._vol_sma = SimpleMovingAverage(int(config.volume_lookback))
        self._momentum_sma = SimpleMovingAverage(int(config.momentum_sma_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._closes: deque[float] = deque(maxlen=int(config.price_gain_lookback) + 2)
        self._entry_price = 0.0
        self._tp1 = self._tp2 = self._tp3 = 0.0
        self._sl1 = self._sl2 = self._sl3 = 0.0
        self._tp1_done = self._tp2_done = self._tp3_done = False
        self._sl1_done = self._sl2_done = self._sl3_done = False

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        if in_position and self._entry_price <= 0.0:
            # Restart: rebuild the tier levels from the actual average fill.
            entry = self._fill_price()
            if entry is not None:
                self._seed_tiers(entry)
        risk_exit = in_position and self._loss_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                self._advance(bar, trade=False)
                return
            self._clear_tiers()
            is_long = False

        if is_long:
            self._manage_tiers(high=high, low=low)
            is_long = self.portfolio.is_net_long(trade_id)

        if self._has_pending():
            self._advance(bar, trade=False)
            return

        entry_sig = self._advance(bar, trade=True)
        if entry_sig and not is_long:
            self._enter(OrderSide.BUY, close)
            self._seed_tiers(close)

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._vol_sma.update_raw(volume)
        self._momentum_sma.update_raw(close)
        self._rsi.update_raw(close)
        if (
            not self._vol_sma.initialized
            or not self._momentum_sma.initialized
            or not self._rsi.initialized
            or len(self._closes) < int(self.config.price_gain_lookback)
        ):
            return None if trade else None
        if not trade:
            return None
        lowest = min(list(self._closes)[-int(self.config.price_gain_lookback) :])
        gain_pct = 0.0 if lowest == 0.0 else (close - lowest) / lowest * 100.0
        volume_spike = volume > float(self._vol_sma.value) * float(self.config.volume_spike_mult)
        price_gain = gain_pct >= float(self.config.price_gain_pct)
        momentum = close > float(self._momentum_sma.value) and float(self._rsi.value) >= float(
            self.config.rsi_threshold
        )
        return volume_spike and price_gain and momentum

    def _seed_tiers(self, entry: float) -> None:
        self._entry_price = entry
        self._tp1 = entry * (1.0 + float(self.config.tp1_pct) / 100.0)
        self._tp2 = entry * (1.0 + float(self.config.tp2_pct) / 100.0)
        self._tp3 = entry * (1.0 + float(self.config.tp3_pct) / 100.0)
        self._sl1 = entry * (1.0 - float(self.config.sl1_pct) / 100.0)
        self._sl2 = entry * (1.0 - float(self.config.sl2_pct) / 100.0)
        self._sl3 = entry * (1.0 - float(self.config.sl3_pct) / 100.0)
        self._tp1_done = self._tp2_done = self._tp3_done = False
        self._sl1_done = self._sl2_done = self._sl3_done = False

    def _manage_tiers(self, *, high: float, low: float) -> None:
        if self._entry_price <= 0.0:
            return
        if not self._tp1_done and high >= self._tp1:
            self._partial(float(self.config.tp1_close_pct))
            self._tp1_done = True
        if not self._tp2_done and high >= self._tp2:
            self._partial(float(self.config.tp2_close_pct))
            self._tp2_done = True
        if not self._tp3_done and high >= self._tp3:
            self._partial(float(self.config.tp3_close_pct))
            self._tp3_done = True
        if not self._sl1_done and low <= self._sl1:
            self._partial(float(self.config.sl1_close_pct))
            self._sl1_done = True
        if not self._sl2_done and low <= self._sl2:
            self._partial(float(self.config.sl2_close_pct))
            self._sl2_done = True
        if not self._sl3_done and low <= self._sl3:
            self._partial(float(self.config.sl3_close_pct))
            self._sl3_done = True
        if not self.portfolio.is_net_long(self.config.instrument_id):
            self._clear_tiers()

    def _partial(self, pct: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        raw = position.quantity.as_double() * (pct / 100.0)
        try:
            qty = self.instrument.make_qty(raw, round_down=True) if self.instrument else None
        except ValueError:
            qty = None
        if qty is None or qty.as_double() <= 0.0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if qty.as_double() >= position.quantity.as_double():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _clear_tiers(self) -> None:
        self._entry_price = 0.0
        self._tp1 = self._tp2 = self._tp3 = 0.0
        self._sl1 = self._sl2 = self._sl3 = 0.0
        self._tp1_done = self._tp2_done = self._tp3_done = False
        self._sl1_done = self._sl2_done = self._sl3_done = False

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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._vol_sma.reset()
        self._momentum_sma.reset()
        self._rsi.reset()
        self._closes.clear()
        self._clear_tiers()
