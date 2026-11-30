from __future__ import annotations

from collections import deque
from datetime import timedelta
import math
from typing import Sequence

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


STRATEGY_SLUG = "shannon-entropy-v2"


def stop_breached(*, side: int, average_entry: float, high: float, low: float,
                  stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded through the percent stop from the fill."""
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side == -1:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False

class ShannonEntropyV2Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entropy_length: PositiveInt = 9
    color_level: PositiveFloat = 0.025
    averaging_length: PositiveInt = 44
    percent_rank_limit: PositiveFloat = 2.0
    include_source: bool = True
    include_volume: bool = True
    print_bands: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ShannonEntropyV2(Strategy):
    """Trade percent-rank extremes of price and volume Shannon information.

    FMZ strategy 365095 uses two-hour bars. A rank below the configured limit
    enters long, while a rank above its symmetric upper limit enters short.
    Opposite entries reverse the net position and there are no separate exits,
    stop losses, or take-profit orders in the source.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces
    ``notional_fraction`` of the account balance; reversals close reduce-only first
    and open only once flat; an added ``stop_loss_pct`` from the average fill
    latches reduce-only closes.
    """

    def __init__(self, config: ShannonEntropyV2Config) -> None:
        super().__init__(config)
        if config.percent_rank_limit >= 50.0:
            raise ValueError("percent_rank_limit must be less than 50")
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
        self._prices: deque[float] = deque(maxlen=int(config.entropy_length))
        self._volumes: deque[float] = deque(maxlen=int(config.entropy_length))
        self._information: deque[float] = deque(maxlen=int(config.averaging_length))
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
            self._advance(data.close.as_double(), data.volume.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(
            bar.close.as_double(),
            bar.volume.as_double(),
            trade=True,
        )
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or self._stop_hit(bar, side):
            self._latch_exit(side)
            return
        if signal is None or self._has_pending():
            return
        if signal == OrderSide.BUY and side != 1:
            self._reverse_to(1, side, close)
        elif signal == OrderSide.SELL and side != -1:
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

    def _advance(self, close: float, volume: float, *, trade: bool) -> OrderSide | None:
        self._prices.append(close)
        self._volumes.append(volume)
        if len(self._prices) < int(self.config.entropy_length):
            return None

        information = self.calculate_information(
            list(self._prices),
            list(self._volumes),
            include_source=self.config.include_source,
            include_volume=self.config.include_volume,
        )
        if information is None:
            return None

        self._information.append(information)
        if len(self._information) < int(self.config.averaging_length):
            return None

        rank = self.calculate_percent_rank(list(self._information))
        if not trade:
            return None
        if rank < float(self.config.percent_rank_limit):
            return OrderSide.BUY
        if rank > 100.0 - float(self.config.percent_rank_limit):
            return OrderSide.SELL
        return None

    @staticmethod
    def calculate_information(
        prices: Sequence[float],
        volumes: Sequence[float],
        *,
        include_source: bool,
        include_volume: bool,
    ) -> float | None:
        """Return volume information minus source information for one window."""
        if len(prices) != len(volumes) or not prices:
            return None

        source_value = 0.0
        if include_source:
            price_information = ShannonEntropyV2._normalized_information(prices)
            if price_information is None:
                return None
            source_value = price_information

        volume_value = 0.0
        if include_volume:
            logged_volumes = [math.log(value) for value in volumes if value > 0.0]
            if len(logged_volumes) != len(volumes):
                return None
            volume_information = ShannonEntropyV2._normalized_information(logged_volumes)
            if volume_information is None:
                return None
            volume_value = volume_information

        return volume_value - source_value

    @staticmethod
    def _normalized_information(values: Sequence[float]) -> float | None:
        total = sum(values)
        if total == 0.0:
            return None
        probabilities = [value / total for value in values]
        if any(value <= 0.0 for value in probabilities):
            return None
        return sum(value * math.log2(value) for value in probabilities)

    @staticmethod
    def calculate_percent_rank(values: Sequence[float]) -> float:
        """Return the percentage of window values strictly below the last value."""
        if not values:
            raise ValueError("values must not be empty")
        if len(values) == 1:
            return 0.0
        current = values[-1]
        return 100.0 * sum(value < current for value in values[:-1]) / (len(values) - 1)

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
        self._prices.clear()
        self._volumes.clear()
        self._information.clear()
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
