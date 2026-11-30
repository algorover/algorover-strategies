from __future__ import annotations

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-market-sentiment-indicator-strategy"
STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99


class MomentumMarketSentimentIndicatorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    market_sentiment_period: PositiveInt = 49
    fast_ema_period: PositiveInt = 40
    slow_ema_period: PositiveInt = 204
    signal_ema_period: PositiveInt = 20
    warmup_days: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MomentumMarketSentimentIndicator(Strategy):
    """Trade long when the volume-normalized sentiment histogram crosses zero.

    Strategy Refactor V3: the legacy balance x notional_fraction sizing is replaced by
    the shared capital-fraction decision with the Runtime exposure snapshot (legacy
    notional_fraction 1.0 maps to order_fraction 1.0 at leverage 1 with envelope 1.0).
    The added ``stop_loss_pct`` loss exit from the actual average fill, or a position
    without a strategy position record (for example after a restart), cancels open
    orders and latches reduce-only closes until actually flat with nothing pending.
    """

    def __init__(self, config: MomentumMarketSentimentIndicatorConfig) -> None:
        super().__init__(config)
        periods = (
            config.market_sentiment_period,
            config.fast_ema_period,
            config.slow_ema_period,
            config.signal_ema_period,
        )
        if any(period < 1 for period in periods):
            raise ValueError("Indicator periods must be positive")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed max_total_exposure_fraction")
        if not STOP_LOSS_PCT_MIN <= float(config.stop_loss_pct) <= STOP_LOSS_PCT_MAX:
            raise ValueError("stop_loss_pct must be within [0.1, 99.99]")

        self.instrument: Instrument | None = None
        self._price_change_ema = ExponentialMovingAverage(int(config.market_sentiment_period))
        self._volume_ema = ExponentialMovingAverage(int(config.market_sentiment_period))
        self._fast_sentiment_ema = ExponentialMovingAverage(int(config.fast_ema_period))
        self._slow_sentiment_ema = ExponentialMovingAverage(int(config.slow_ema_period))
        self._signal_ema = ExponentialMovingAverage(int(config.signal_ema_period))
        self._previous_close: float | None = None
        self._previous_histogram: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance_signal(data.close.as_double(), data.volume.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        signal = self._advance_signal(bar.close.as_double(), bar.volume.as_double())
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        in_position = is_long or self.portfolio.is_net_short(instrument_id)
        stop_hit = in_position and self._stop_hit(bar.low.as_double(), is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit():
                return
            is_long = in_position = False
        if signal is None or self._has_pending_orders():
            return

        if is_long and signal["crossed_below"]:
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not in_position and signal["crossed_above"]:
            self._enter_long(bar.close.as_double())

    def _stop_hit(self, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, scaled by 100 to avoid float misses.

        A missing strategy position record or an unexpected short is exited, never held.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _advance_signal(self, close: float, volume: float) -> dict[str, float | bool] | None:
        """Advance one closed bar and return histogram crossing flags when ready."""
        previous_close = self._previous_close
        self._previous_close = close
        self._volume_ema.update_raw(volume)
        if previous_close is None:
            return None

        price_change = close - previous_close
        self._price_change_ema.update_raw(price_change)
        if not self._price_change_ema.initialized or not self._volume_ema.initialized:
            return None

        smoothed_volume = float(self._volume_ema.value)
        if smoothed_volume == 0.0:
            return None
        sentiment = float(self._price_change_ema.value) / smoothed_volume * 100_000_000.0
        self._fast_sentiment_ema.update_raw(sentiment)
        self._slow_sentiment_ema.update_raw(sentiment)
        if not self._fast_sentiment_ema.initialized or not self._slow_sentiment_ema.initialized:
            return None

        macd = float(self._fast_sentiment_ema.value) - float(self._slow_sentiment_ema.value)
        self._signal_ema.update_raw(macd)
        if not self._signal_ema.initialized:
            return None

        histogram = macd - float(self._signal_ema.value)
        previous_histogram = self._previous_histogram
        self._previous_histogram = histogram
        if previous_histogram is None:
            return {
                "histogram": histogram,
                "crossed_above": False,
                "crossed_below": False,
            }
        return {
            "histogram": histogram,
            "crossed_above": previous_histogram <= 0.0 < histogram,
            "crossed_below": previous_histogram >= 0.0 > histogram,
        }

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._price_change_ema.reset()
        self._volume_ema.reset()
        self._fast_sentiment_ema.reset()
        self._slow_sentiment_ema.reset()
        self._signal_ema.reset()
        self._previous_close = None
        self._previous_histogram = None
        self._exit_pending = False
