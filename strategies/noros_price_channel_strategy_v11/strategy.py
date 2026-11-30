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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "noros-price-channel-strategy-v11"


class NorosPriceChannelStrategyV11Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_period: PositiveInt = 30
    body_average_period: PositiveInt = 10
    rsi_period: PositiveInt = 2
    allow_long: bool = True
    allow_short: bool = True
    use_color_signals: bool = True
    use_rsi_signals: bool = True
    leverage: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class NorosPriceChannelStrategyV11(Strategy):
    """Trade the FMZ Noro v1.1 close-price channel signals on hourly bars.

    The channel includes the current close. Color entries intentionally use two
    falling candles for long signals and two rising candles for short signals,
    matching the source rather than conventional trend-following direction.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    x ``leverage`` sizing; ``leverage`` stays the venue/order multiple). An opposite
    signal closes reduce-only first and opens only in ``on_position_closed`` once flat
    with nothing pending. The candle-body exit is not a loss exit, so ``stop_loss_pct``
    closes when a completed bar breaches that distance from the actual average entry
    (also after a restart); a net position without a strategy position record is closed.
    Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: NorosPriceChannelStrategyV11Config) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 2 <= config.channel_period <= 200:
            raise ValueError("channel_period must be between 2 and 200")
        if not 1.0 <= config.leverage <= 100.0:
            raise ValueError("leverage must be between 1 and 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.channel_period))
        self._bar_directions: deque[int] = deque(maxlen=2)
        self._bodies: deque[float] = deque(maxlen=int(config.body_average_period))
        self._seed_gains: deque[float] = deque(maxlen=int(config.rsi_period))
        self._seed_losses: deque[float] = deque(maxlen=int(config.rsi_period))
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._previous_close: float | None = None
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
            self._advance_values(
                open_=data.open.as_double(),
                close=data.close.as_double(),
                is_long=False,
                is_short=False,
                record_only=True,
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        signals = self._advance_values(
            open_=bar.open.as_double(),
            close=bar.close.as_double(),
            is_long=is_long,
            is_short=is_short,
            record_only=False,
        )
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        if signals["exit"]:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if signals["up"]:
            if is_short:
                if self.config.allow_long:
                    self._flip(OrderSide.BUY, close)
                else:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif self.config.allow_long and not is_long:
                self._enter(OrderSide.BUY, close)
        elif signals["down"]:
            if is_long:
                if self.config.allow_short:
                    self._flip(OrderSide.SELL, close)
                else:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif self.config.allow_short and not is_short:
                self._enter(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _advance_values(
        self,
        *,
        open_: float,
        close: float,
        is_long: bool,
        is_short: bool,
        record_only: bool,
    ) -> dict[str, bool] | None:
        """Advance indicator state and return up, down, and exit decisions."""
        body = abs(close - open_)
        direction = 1 if close > open_ else (-1 if close < open_ else 0)
        self._update_rsi(close)
        self._closes.append(close)
        self._bar_directions.append(direction)
        self._bodies.append(body)

        if (
            record_only
            or len(self._closes) < int(self.config.channel_period)
            or len(self._bar_directions) < 2
            or len(self._bodies) < int(self.config.body_average_period)
        ):
            return None

        center = (max(self._closes) + min(self._closes)) / 2.0
        average_body = sum(self._bodies) / float(len(self._bodies))
        two_red = sum(self._bar_directions) / 2.0 == -1.0
        two_green = sum(self._bar_directions) / 2.0 == 1.0
        fast_rsi = self._current_rsi()

        color_up = self.config.use_color_signals and two_red and close > center
        color_down = self.config.use_color_signals and two_green and close < center
        rsi_up = (
            self.config.use_rsi_signals
            and fast_rsi is not None
            and fast_rsi < 25.0
            and close > center
        )
        rsi_down = (
            self.config.use_rsi_signals
            and fast_rsi is not None
            and fast_rsi > 75.0
            and close < center
        )
        exit_signal = (
            ((is_long and close > open_) or (is_short and close < open_))
            and body > average_body / 2.0
        )
        return {
            "up": color_up or rsi_up,
            "down": color_down or rsi_down,
            "exit": exit_signal,
        }

    def _update_rsi(self, close: float) -> None:
        if self._previous_close is None:
            self._previous_close = close
            return
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        period = int(self.config.rsi_period)

        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) == period:
                self._average_gain = sum(self._seed_gains) / float(period)
                self._average_loss = sum(self._seed_losses) / float(period)
            return

        self._average_gain = (self._average_gain * (period - 1) + gain) / float(period)
        self._average_loss = (self._average_loss * (period - 1) + loss) / float(period)

    def _current_rsi(self) -> float | None:
        if self._average_gain is None or self._average_loss is None:
            return None
        if self._average_loss == 0.0:
            return 100.0
        if self._average_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + self._average_gain / self._average_loss)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _quantity(self, price: float):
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
        self._bar_directions.clear()
        self._bodies.clear()
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self._previous_close = None
        self._exit_pending = False
        self._deferred_entry = None
