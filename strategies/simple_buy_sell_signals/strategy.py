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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "simple-buy-sell-signals"


def stop_breached(*, side: int, average_entry: float, high: float, low: float,
                  stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded through the percent stop from the fill."""
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side == -1:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False

class SimpleBuySellSignalsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 9
    rsi_upper: PositiveFloat = 60.0
    rsi_lower: PositiveFloat = 40.0
    sma_length: PositiveInt = 21
    blend_ema_length: PositiveInt = 50
    signal_ema_length: PositiveInt = 35
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 12
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SimpleBuySellSignals(Strategy):
    """Trade the original long and short signals on completed four-hour bars.

    Both FMZ signals use the same upward crossover. The RSI state selects the
    direction: an upper-band state enters long and a lower-band state enters
    short. Opposite entries reverse the net position through ``strategy.entry``
    semantics, while repeated entries in the current direction are ignored.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces
    ``notional_fraction`` of the account balance; reversals close reduce-only first
    and open only once flat; an added ``stop_loss_pct`` from the average fill
    latches reduce-only closes.
    """

    def __init__(self, config: SimpleBuySellSignalsConfig) -> None:
        super().__init__(config)
        if config.rsi_lower >= config.rsi_upper:
            raise ValueError("rsi_lower must be less than rsi_upper")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.sma_length))
        self._blend_ema: float | None = None
        self._signal_ema: float | None = None
        self._previous_ma1: float | None = None
        self._previous_ma2: float | None = None
        self._previous_close: float | None = None
        self._rsi_seed_gains: list[float] = []
        self._rsi_seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._previous_rsi: float | None = None
        self._exit_pending = False
        self._pending_reversal = 0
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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        long_signal, short_signal = self._advance(bar.close.as_double())
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or self._stop_hit(bar, side):
            self._latch_exit(side)
            return
        if self._has_pending():
            return

        # Pine strategy.entry reverses an opposite net position by default.
        if long_signal and side != 1:
            self._reverse_to(1, side, close)
        elif short_signal and side != -1:
            self._reverse_to(-1, side, close)

    def _reverse_to(self, target: int, side: int, price: float) -> None:
        if side != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._submit_entry(target, price)

    def on_position_closed(self, event) -> None:
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._submit_entry(target, self._last_close)

    def _advance(self, close: float) -> tuple[bool, bool]:
        """Update bar-close state and return ``(long_signal, short_signal)``."""
        self._closes.append(close)
        self._blend_ema = self._update_ema(
            self._blend_ema,
            close,
            int(self.config.blend_ema_length),
        )
        self._signal_ema = self._update_ema(
            self._signal_ema,
            close,
            int(self.config.signal_ema_length),
        )
        current_rsi = self._update_rsi(close)

        long_signal = False
        short_signal = False
        if len(self._closes) == int(self.config.sma_length):
            sma = sum(self._closes) / len(self._closes)
            ma1 = (sma + self._blend_ema) / 2.0
            ma2 = self._signal_ema
            crossed_up = (
                self._previous_ma1 is not None
                and self._previous_ma2 is not None
                and self._previous_ma1 <= self._previous_ma2
                and ma1 > ma2
            )
            long_signal, short_signal = self._classify_signal(
                crossed_up,
                current_rsi,
                self._previous_rsi,
            )
            self._previous_ma1 = ma1
            self._previous_ma2 = ma2

        if current_rsi is not None:
            self._previous_rsi = current_rsi
        return long_signal, short_signal

    @staticmethod
    def _update_ema(previous: float | None, value: float, length: int) -> float:
        """Return the next Pine-compatible EMA value seeded from the source."""
        if previous is None:
            return value
        alpha = 2.0 / (length + 1.0)
        return alpha * value + (1.0 - alpha) * previous

    def _update_rsi(self, close: float) -> float | None:
        """Return Wilder RSI after its seed window, otherwise ``None``."""
        if self._previous_close is None:
            self._previous_close = close
            return None

        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        length = int(self.config.rsi_length)

        if self._average_gain is None or self._average_loss is None:
            self._rsi_seed_gains.append(gain)
            self._rsi_seed_losses.append(loss)
            if len(self._rsi_seed_gains) < length:
                return None
            self._average_gain = sum(self._rsi_seed_gains) / length
            self._average_loss = sum(self._rsi_seed_losses) / length
        else:
            self._average_gain = ((length - 1) * self._average_gain + gain) / length
            self._average_loss = ((length - 1) * self._average_loss + loss) / length

        if self._average_loss == 0.0:
            return 100.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def _classify_signal(
        self,
        crossed_up: bool,
        current_rsi: float | None,
        previous_rsi: float | None,
    ) -> tuple[bool, bool]:
        """Map the shared upward crossover and RSI state to both directions."""
        if not crossed_up or current_rsi is None or previous_rsi is None:
            return False, False
        long_signal = current_rsi > float(self.config.rsi_upper) and previous_rsi >= float(
            self.config.rsi_lower,
        )
        short_signal = current_rsi < float(self.config.rsi_lower) and previous_rsi <= float(
            self.config.rsi_upper,
        )
        return long_signal, short_signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, target: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
                reduce_only=False,
            ),
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _stop_hit(self, bar: Bar, side: int) -> bool:
        """Percent stop from the actual average fill; also covers a restarted position."""
        if side == 0:
            return False
        average_entry = self._average_entry()
        if average_entry is None:
            return True
        return stop_breached(
            side=side, average_entry=average_entry, high=bar.high.as_double(),
            low=bar.low.as_double(), stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._blend_ema = None
        self._signal_ema = None
        self._previous_ma1 = None
        self._previous_ma2 = None
        self._previous_close = None
        self._rsi_seed_gains.clear()
        self._rsi_seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self._previous_rsi = None
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
