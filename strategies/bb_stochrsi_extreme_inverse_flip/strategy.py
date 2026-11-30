from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self._length = length
        self._prev_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None or self._avg_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self._length:
                return None
            self._avg_gain = sum(self._seed_gains) / self._length
            self._avg_loss = sum(self._seed_losses) / self._length
        else:
            weight = self._length - 1
            self._avg_gain = (self._avg_gain * weight + gain) / self._length
            self._avg_loss = (self._avg_loss * weight + loss) / self._length
        if self._avg_loss == 0.0:
            self.value = 100.0
        elif self._avg_gain == 0.0:
            self.value = 0.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value

    def reset(self) -> None:
        self._prev_close = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._avg_gain = None
        self._avg_loss = None
        self.value = None


class BbStochrsiExtremeInverseFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    upper_limit: PositiveFloat = 90.0
    lower_limit: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 0.03
    warmup_days: PositiveInt = 30


class BbStochrsiExtremeInverseFlip(Strategy):
    """BB re-entry plus prior StochRSI extreme, with executable inverse entries.

    FMZ index 4509 (布林带随机RSI极值信号策略-Bollinger-Bands-Stochastic-RSI-Extreme-Signal-Strategy.md).
    Pine ``Bear`` (prior close above upper band, current close back inside, prior K/D
    above ``upper_limit``) calls ``strategy.entry('Enter Long', strategy.long)``.
    Pine ``Bull`` (prior close below lower band, current close back inside, prior K/D
    below ``lower_limit``) calls ``strategy.entry('Enter Short', strategy.short)``.
    Overview text is inverse of those ``strategy.entry`` sides; executable Pine wins.
    No ``strategy.close``; opposite entry flips via netting. ``else if`` keeps Bear
    preferred when both fire. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbStochrsiExtremeInverseFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._rsi_window: deque[float] = deque(maxlen=int(config.stoch_length))
        self._k_window: deque[float] = deque(maxlen=int(config.smooth_k))
        self._d_window: deque[float] = deque(maxlen=int(config.smooth_d))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_k: float | None = None
        self._prev_d: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0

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
        enter_long, enter_short = self._advance(bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._refresh_stop_from_position(long=is_long)
        if is_long and self._stop_price > 0.0 and close <= self._stop_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_stop()
            return
        if is_short and self._stop_price > 0.0 and close >= self._stop_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_stop()
            return
        pending = self._has_pending()
        if enter_long and not pending:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
        elif enter_short and not pending:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)

    def _refresh_stop_from_position(self, *, long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        entry = float(positions[0].avg_px_open)
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        self._entry_price = entry
        self._stop_price = (
            entry * (1.0 - stop_fraction)
            if long
            else entry * (1.0 + stop_fraction)
        )

    def _clear_stop(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        prev_k = self._prev_k
        prev_d = self._prev_d

        self._closes.append(close)
        bb_len = int(self.config.bb_length)
        bands_ready = len(self._closes) >= bb_len
        upper = lower = 0.0
        if bands_ready:
            window = list(self._closes)
            basis = sum(window) / bb_len
            stdev = sqrt(sum((x - basis) ** 2 for x in window) / bb_len)
            upper = basis + float(self.config.bb_mult) * stdev
            lower = basis - float(self.config.bb_mult) * stdev

        rsi = self._rsi.update(close)
        k = d = None
        if rsi is not None:
            self._rsi_window.append(rsi)
            stoch_len = int(self.config.stoch_length)
            if len(self._rsi_window) >= stoch_len:
                lo = min(self._rsi_window)
                hi = max(self._rsi_window)
                raw = 50.0 if hi <= lo else 100.0 * (rsi - lo) / (hi - lo)
                self._k_window.append(raw)
                if len(self._k_window) >= int(self.config.smooth_k):
                    k = sum(self._k_window) / len(self._k_window)
                    self._d_window.append(k)
                    if len(self._d_window) >= int(self.config.smooth_d):
                        d = sum(self._d_window) / len(self._d_window)

        if bands_ready:
            self._prev_close = close
            self._prev_upper = upper
            self._prev_lower = lower
        if k is not None and d is not None:
            self._prev_k = k
            self._prev_d = d

        if (
            not trade
            or not bands_ready
            or k is None
            or d is None
            or prev_close is None
            or prev_upper is None
            or prev_lower is None
            or prev_k is None
            or prev_d is None
        ):
            return False, False

        bear = (
            prev_close > prev_upper
            and close < upper
            and prev_k > float(self.config.upper_limit)
            and prev_d > float(self.config.upper_limit)
        )
        bull = (
            prev_close < prev_lower
            and close > lower
            and prev_k < float(self.config.lower_limit)
            and prev_d < float(self.config.lower_limit)
        )
        if bear:
            return True, False
        if bull:
            return False, True
        return False, False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-stochrsi-extreme-inverse-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-stochrsi-extreme-inverse-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi.reset()
        self._rsi_window.clear()
        self._k_window.clear()
        self._d_window.clear()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._prev_k = None
        self._prev_d = None
        self._clear_stop()
