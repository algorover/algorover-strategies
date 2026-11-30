from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log, sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def pearson_correlation(left: tuple[float, ...], right: tuple[float, ...]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    covariance = sum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left, right, strict=True)
    )
    left_variance = sum((value - left_mean) ** 2 for value in left)
    right_variance = sum((value - right_mean) ** 2 for value in right)
    denominator = sqrt(left_variance * right_variance)
    if denominator == 0.0:
        return None
    return covariance / denominator


def rolling_mean(values: tuple[float, ...]) -> float:
    return sum(values) / len(values)


def rolling_stdev(values: tuple[float, ...]) -> float:
    mean = rolling_mean(values)
    return sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def beta_from_corr(corr: float | None, stdev_x: float, close_stdev: float) -> float:
    if corr is None or stdev_x == 0.0 or close_stdev == 0.0:
        return 0.0
    return corr * (close_stdev / stdev_x)


STRATEGY_SLUG = "mfr-residual-band-rsi-bracket"


class MfrResidualBandRsiBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    regression_length: PositiveInt = 300
    use_outlier_filter: bool = False
    use_price_lag2: bool = False
    stop_loss_pct: PositiveFloat = 0.03
    take_profit_pct: PositiveFloat = 0.05
    residual_std_length: PositiveInt = 50
    residual_std_factor: PositiveFloat = 2.0
    use_rsi_filter: bool = True
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    use_synergy_term: bool = True
    use_log_volume: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MfrResidualBandRsiBracket(Strategy):
    """Multi-factor regression residual bands with optional RSI filter and brackets.

    FMZ index 3827 (Multi-Factor-Regression-and-Dynamic-Price-Band-Quantitative-
    Trading-System.md). Pine predicts price from BTC.D proxy (trade close),
    volume, price lags, synergy and log-volume betas; long below lower band with
    RSI oversold, short above upper with RSI overbought.     Brackets at 3% SL / 5% TP. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    ``request.security("SWAP")`` maps to trade-instrument close (BTC perp context).

    Changelog 2026-08-17: require ``regression_length + 1`` closes before lag1
    correlation so lag1/filtered windows align (Pine ``ta.correlation`` pairing).

    The RSI filter compares the Nautilus ``RelativeStrengthIndex`` value (0-1 scale) with
    the 0-100 thresholds, so at the defaults longs always pass it and shorts never do; this
    signal behaviour is kept unchanged.

    One net position. Opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot. A flip closes reduce-only first and defers
    the new entry until ``on_position_closed`` proves the account flat with no pending
    orders. After a restart an open position without recorded brackets rebuilds them from
    the actual average entry price; a net position without a strategy position record is
    closed through a persistent exit latch (cancel orders, keep closing until flat).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flips,
    bracket rebuild on restart and exit latch.
    """

    def __init__(self, config: MfrResidualBandRsiBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction of at least 0.001 and below 1")
        if not 0.001 <= config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be a fraction of at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        reg_len = int(config.regression_length)
        resid_len = int(config.residual_std_length)
        need = reg_len + resid_len + 5
        self._closes: deque[float] = deque(maxlen=need)
        self._volumes: deque[float] = deque(maxlen=need)
        self._filtered_closes: deque[float | None] = deque(maxlen=need)
        self._residuals: deque[float] = deque(maxlen=resid_len)
        self._rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._ready = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        state = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if state is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        if (is_long or is_short) and not self._ensure_bracket(is_long=is_long):
            # Net position without a strategy position record: exit, never hold unprotected.
            self._latch_exit(True)
            return
        if is_long:
            if high >= self._take_profit_price or low <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_bracket()
                is_long = False
        elif is_short:
            if low <= self._take_profit_price or high >= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_bracket()
                is_short = False
        if self._has_pending():
            return
        sl_pct = float(self.config.stop_loss_pct)
        tp_pct = float(self.config.take_profit_pct)
        if state["long_signal"] and not is_long:
            self._open(OrderSide.BUY, close, close * (1.0 - sl_pct), close * (1.0 + tp_pct),
                       close_first=is_short)
        elif state["short_signal"] and not is_short:
            self._open(OrderSide.SELL, close, close * (1.0 + sl_pct), close * (1.0 - tp_pct),
                       close_first=is_long)

    def _open(self, side: OrderSide, price: float, stop: float, take_profit: float, *,
              close_first: bool) -> None:
        if close_first:
            # Close the old side first; open only once actually flat with nothing pending.
            self._deferred_entry = (side, price, stop, take_profit)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price, stop, take_profit)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._reset_bracket()
        if self._deferred_entry is None:
            return
        side, price, stop, take_profit = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, stop, take_profit)

    def _ensure_bracket(self, *, is_long: bool) -> bool:
        """Rebuild missing brackets from the actual average entry; False when no record exists."""
        if self._stop_price > 0.0 and self._take_profit_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        sl_pct = float(self.config.stop_loss_pct)
        tp_pct = float(self.config.take_profit_pct)
        if is_long:
            self._stop_price = entry * (1.0 - sl_pct)
            self._take_profit_price = entry * (1.0 + tp_pct)
        else:
            self._stop_price = entry * (1.0 + sl_pct)
            self._take_profit_price = entry * (1.0 - tp_pct)
        return True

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
        self._reset_bracket()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._volumes.append(volume)
        self._rsi.update_raw(close)

        reg_len = int(self.config.regression_length)
        if len(self._closes) < reg_len + 1:
            return None
        if self.config.use_price_lag2 and len(self._closes) < reg_len + 2:
            return None

        closes_window = tuple(list(self._closes)[-reg_len:])
        price_mean = rolling_mean(closes_window)
        price_stdev = rolling_stdev(closes_window)
        if price_stdev == 0.0:
            z_score = 0.0
        else:
            z_score = (close - price_mean) / price_stdev
        is_outlier = abs(z_score) > 3.0
        filtered_close = None if self.config.use_outlier_filter and is_outlier else close
        self._filtered_closes.append(filtered_close)

        filtered_window = tuple(
            value for value in list(self._filtered_closes)[-reg_len:] if value is not None
        )
        if len(filtered_window) < reg_len:
            return None
        close_stdev = rolling_stdev(filtered_window)

        btc_dom = close
        vol = volume
        price_lag1 = self._closes[-2]
        price_lag2 = self._closes[-3] if len(self._closes) >= 3 else price_lag1
        synergy = btc_dom * vol
        log_volume = log(vol + 1.0)

        btc_dom_window = closes_window
        vol_window = tuple(list(self._volumes)[-reg_len:])
        lag1_window = tuple(list(self._closes)[-reg_len - 1 : -1])
        lag2_window = tuple(list(self._closes)[-reg_len - 2 : -2])
        synergy_window = tuple(b * v for b, v in zip(btc_dom_window, vol_window, strict=True))
        log_vol_window = tuple(log(v + 1.0) for v in vol_window)

        beta_btc = beta_from_corr(
            pearson_correlation(btc_dom_window, filtered_window),
            rolling_stdev(btc_dom_window),
            close_stdev,
        )
        beta_vol = beta_from_corr(
            pearson_correlation(vol_window, filtered_window),
            rolling_stdev(vol_window),
            close_stdev,
        )
        beta_lag1 = beta_from_corr(
            pearson_correlation(lag1_window, filtered_window),
            rolling_stdev(lag1_window),
            close_stdev,
        )
        beta_lag2 = beta_from_corr(
            pearson_correlation(lag2_window, filtered_window),
            rolling_stdev(lag2_window),
            close_stdev,
        )
        beta_synergy = beta_from_corr(
            pearson_correlation(synergy_window, filtered_window),
            rolling_stdev(synergy_window),
            close_stdev,
        )
        beta_log_vol = beta_from_corr(
            pearson_correlation(log_vol_window, filtered_window),
            rolling_stdev(log_vol_window),
            close_stdev,
        )

        alpha = price_mean
        predicted = alpha
        predicted += beta_btc * (btc_dom - rolling_mean(btc_dom_window))
        predicted += beta_vol * (vol - rolling_mean(vol_window))
        predicted += beta_lag1 * (price_lag1 - rolling_mean(lag1_window))
        if self.config.use_price_lag2:
            predicted += beta_lag2 * (price_lag2 - rolling_mean(lag2_window))
        if self.config.use_synergy_term:
            predicted += beta_synergy * (synergy - rolling_mean(synergy_window))
        if self.config.use_log_volume:
            predicted += beta_log_vol * (log_volume - rolling_mean(log_vol_window))

        residual = close - predicted
        self._residuals.append(residual)
        resid_len = int(self.config.residual_std_length)
        if len(self._residuals) < resid_len:
            return None
        resid_stdev = rolling_stdev(tuple(self._residuals))
        upper = predicted + float(self.config.residual_std_factor) * resid_stdev
        lower = predicted - float(self.config.residual_std_factor) * resid_stdev

        long_signal = close < lower
        short_signal = close > upper
        if self.config.use_rsi_filter and self._rsi.initialized:
            rsi_val = self._rsi.value
            long_signal = long_signal and rsi_val < float(self.config.rsi_oversold)
            short_signal = short_signal and rsi_val > float(self.config.rsi_overbought)
        elif self.config.use_rsi_filter:
            return None

        self._ready = True
        if not trade:
            return None
        return {"long_signal": long_signal, "short_signal": short_signal}

    def _enter(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self._stop_price = stop
        self._take_profit_price = take_profit
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _reset_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._volumes.clear()
        self._filtered_closes.clear()
        self._residuals.clear()
        self._rsi.reset()
        self._reset_bracket()
        self._ready = False
        self._exit_pending = False
        self._deferred_entry = None
