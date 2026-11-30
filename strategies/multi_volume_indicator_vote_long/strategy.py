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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-volume-indicator-vote-long"


class MultiVolumeIndicatorVoteLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    mfi_length: PositiveInt = 14
    cmf_length: PositiveInt = 20
    fast_vol_length: PositiveInt = 5
    slow_vol_length: PositiveInt = 10
    signal_threshold: PositiveInt = 4
    mfi_oversold: PositiveFloat = 40.0
    mfi_overbought: PositiveFloat = 60.0
    vrsi_oversold: PositiveFloat = 40.0
    vrsi_overbought: PositiveFloat = 60.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class MultiVolumeIndicatorVoteLong(Strategy):
    """Seven volume indicators vote long; sell vote closes position.

    FMZ index 4228 (Multi-Volume-Momentum-Combined-Trading-Strategy.md).
    Buy when more than four of OBV, A/D, CMF, MFI, VWAP, volume oscillator, and
    volume RSI agree; close long when sell vote exceeds threshold. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``. Daily ``ta.vwap`` approximated as bar typical price;
    MFI money-flow loop matches Pine ``close[i]`` indexing. Managed ``order_fraction``
    sizing replaces Pine default sizing.

    Managed runtime (Strategy Refactor V3): one long position sized by
    ``capital_fraction_decision`` against the Runtime exposure snapshot. The source
    has no loss exit, so an added ``stop_loss_pct`` stop from the actual average fill
    cancels open orders and latches reduce-only closing until flat (no entry on that
    path).
    Changelog 2026-08-18: fix MFI flow index order + daily VWAP session proxy.
    """

    def __init__(self, config: MultiVolumeIndicatorVoteLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction exposure envelope must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._cmf_vol_ma = SimpleMovingAverage(int(config.cmf_length))
        self._cmf_money_ma = SimpleMovingAverage(int(config.cmf_length))
        self._fast_vol = SimpleMovingAverage(int(config.fast_vol_length))
        self._slow_vol = SimpleMovingAverage(int(config.slow_vol_length))
        self._vrsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._obv = 0.0
        self._ad = 0.0
        self._prev_obv: float | None = None
        self._prev_ad: float | None = None
        self._mfi_closes: deque[float] = deque(maxlen=int(config.mfi_length) + 1)
        self._mfi_money: deque[float] = deque(maxlen=int(config.mfi_length))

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
        buy_sig, sell_sig = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            self._latch_exit(not self.portfolio.is_flat(self.config.instrument_id))
            return
        if self._has_pending():
            return
        close = bar.close.as_double()
        if sell_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif buy_sig and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hl_range = high - low
        if volume > 0.0 and hl_range > 0.0:
            mf_mult = ((close - low) - (high - close)) / hl_range
        else:
            mf_mult = 0.0
        money_flow_vol = mf_mult * volume
        self._cmf_money_ma.update_raw(money_flow_vol)
        self._cmf_vol_ma.update_raw(volume)
        self._fast_vol.update_raw(volume)
        self._slow_vol.update_raw(volume)
        self._vrsi.update_raw(volume)

        if self._prev_obv is not None:
            if close > self._mfi_closes[-1] if self._mfi_closes else False:
                self._obv += volume
            elif close < (self._mfi_closes[-1] if self._mfi_closes else close):
                self._obv -= volume
        else:
            self._obv = volume
        self._ad += money_flow_vol

        typical = (high + low + close) / 3.0
        # Daily bars: session VWAP ≈ typical price (no intrabar path).
        vwap = typical

        self._mfi_closes.append(close)
        self._mfi_money.append(typical * volume)

        buy_sig = sell_sig = False
        if trade and self._prev_obv is not None and self._prev_ad is not None:
            cmf = (
                float(self._cmf_money_ma.value) / float(self._cmf_vol_ma.value)
                if self._cmf_vol_ma.initialized and float(self._cmf_vol_ma.value) != 0.0
                else 0.0
            )
            positive_flow = 0.0
            negative_flow = 0.0
            closes = list(self._mfi_closes)
            monies = list(self._mfi_money)
            mfi_len = int(self.config.mfi_length)
            for i in range(mfi_len):
                j = len(closes) - 1 - i
                if j <= 0:
                    break
                money_idx = min(j, len(monies) - 1)
                if closes[j] > closes[j - 1]:
                    positive_flow += monies[money_idx]
                elif closes[j] < closes[j - 1]:
                    negative_flow += monies[money_idx]
            mfi = (
                100.0 - (100.0 / (1.0 + (positive_flow / negative_flow)))
                if negative_flow > 0.0
                else 100.0
            )
            vol_osc = (
                float(self._fast_vol.value) - float(self._slow_vol.value)
                if self._fast_vol.initialized and self._slow_vol.initialized
                else 0.0
            )
            vrsi = float(self._vrsi.value) if self._vrsi.initialized else 50.0
            buy_count = 0
            sell_count = 0
            buy_count += 1 if self._obv > self._prev_obv else 0
            sell_count += 1 if self._obv < self._prev_obv else 0
            buy_count += 1 if self._ad > self._prev_ad else 0
            sell_count += 1 if self._ad < self._prev_ad else 0
            buy_count += 1 if cmf > 0.0 else 0
            sell_count += 1 if cmf < 0.0 else 0
            buy_count += 1 if mfi < float(self.config.mfi_oversold) else 0
            sell_count += 1 if mfi > float(self.config.mfi_overbought) else 0
            buy_count += 1 if close < vwap else 0
            sell_count += 1 if close > vwap else 0
            buy_count += 1 if vol_osc > 0.0 else 0
            sell_count += 1 if vol_osc < 0.0 else 0
            buy_count += 1 if vrsi < float(self.config.vrsi_oversold) else 0
            sell_count += 1 if vrsi > float(self.config.vrsi_overbought) else 0
            threshold = int(self.config.signal_threshold)
            buy_sig = buy_count > threshold
            sell_sig = sell_count > threshold

        self._prev_obv = self._obv
        self._prev_ad = self._ad
        return buy_sig, sell_sig

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_hit(self, low: float) -> bool:
        """Long percent stop from the actual average fill; a missing record fails closed."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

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
        """Size one opening from the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self._cmf_vol_ma.reset()
        self._cmf_money_ma.reset()
        self._fast_vol.reset()
        self._slow_vol.reset()
        self._vrsi.reset()
        self._obv = 0.0
        self._ad = 0.0
        self._prev_obv = self._prev_ad = None
        self._mfi_closes.clear()
        self._mfi_money.clear()
