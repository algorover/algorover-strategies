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

STRATEGY_SLUG = "ema-fan-leg-long"
EMA_COUNT = 8
PAIR_COUNT = EMA_COUNT - 1


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaFanLegLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period_1: PositiveInt = 8
    ema_period_2: PositiveInt = 13
    ema_period_3: PositiveInt = 21
    ema_period_4: PositiveInt = 34
    ema_period_5: PositiveInt = 55
    ema_period_6: PositiveInt = 89
    ema_period_7: PositiveInt = 144
    ema_period_8: PositiveInt = 233
    enable_ema_1: bool = True
    enable_ema_2: bool = True
    enable_ema_3: bool = True
    enable_ema_4: bool = True
    enable_ema_5: bool = True
    enable_ema_6: bool = True
    enable_ema_7: bool = True
    enable_ema_8: bool = True
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class EmaFanLegLong(Strategy):
    """EMA fan pairwise crossover long legs with independent closes.

    FMZ index 3740 (Multi-Timeframe-Dynamic-EMA-Trading-Strategy.md). Seven
    adjacent EMA crossover pairs each open a long leg sized as
    ``order_fraction / enabled_pair_count``; crossunder closes that leg.
    Pine ``window()`` date filter omitted (always true in source). Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. NETTING account tracks virtual
    legs with partial closes per pair.

    Managed runtime contract (V3): the fan budget ``order_fraction`` of
    ``initial_capital x leverage`` is split into one leg per enabled pair
    (``strategy_size_multiplier = 1 / enabled_pair_count``), so at most seven legs
    total ``order_fraction``. Each leg is sized once by the shared capital-fraction
    decision against the Runtime exposure snapshot; legs opened on the same bar are
    excluded from the snapshot and added back at their submitted notional so each is
    counted exactly once. A leg exit sells that leg's submitted quantity reduce-only
    (capped by the actual position); the last active leg closes the whole position.
    The eight source list parameters are flattened into ``ema_period_1..8`` and
    ``enable_ema_1..8`` with unchanged values. A migration-added percent stop
    (``stop_loss_pct``) from the actual average fill, checked on completed bars,
    cancels orders and latches reduce-only closes until flat with no pending orders.
    A position with no leg state (e.g. after a restart) is closed through the same
    latch.
    """

    def __init__(self, config: EmaFanLegLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        # All legs together total order_fraction (one 1/enabled share per enabled pair).
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._periods = tuple(
            int(getattr(config, f"ema_period_{i}")) for i in range(1, EMA_COUNT + 1)
        )
        self._enabled = tuple(
            bool(getattr(config, f"enable_ema_{i}")) for i in range(1, EMA_COUNT + 1)
        )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._emas = [ExponentialMovingAverage(p) for p in self._periods]
        self._prev_values: list[float | None] = [None] * EMA_COUNT
        self._leg_active = [False] * PAIR_COUNT
        self._leg_qty = [0.0] * PAIR_COUNT
        self._exit_pending = False
        enabled_pairs = 0
        for i in range(PAIR_COUNT):
            if self._enabled[i] and self._enabled[i + 1]:
                enabled_pairs += 1
        self._enabled_pairs = max(enabled_pairs, 1)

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
        events = self._advance(bar, trade=True)
        if (self._exit_pending or self._stop_breached(bar)) and self._latch_exit():
            return
        if self._has_pending():
            return
        if self._untracked_position() and self._latch_exit():
            return
        if events is None:
            return
        close = bar.close.as_double()
        prior_legs: list[tuple[str, float]] = []
        for leg_index, event in events:
            if event == "enter" and not self._leg_active[leg_index]:
                submitted = self._enter_leg(leg_index, close, tuple(prior_legs))
                if submitted is not None:
                    prior_legs.append(submitted)
            elif event == "exit" and self._leg_active[leg_index]:
                self._exit_leg(leg_index)

    def _pair_enabled(self, index: int) -> bool:
        return bool(self._enabled[index] and self._enabled[index + 1])

    def _advance(self, bar: Bar, *, trade: bool) -> list[tuple[int, str]] | None:
        close = bar.close.as_double()
        prev = self._prev_values
        values: list[float] = []
        for ema in self._emas:
            ema.update_raw(close)
            if not ema.initialized:
                return None
            values.append(float(ema.value))

        events: list[tuple[int, str]] = []
        if trade:
            for i in range(PAIR_COUNT):
                if not self._pair_enabled(i):
                    continue
                p_fast, p_slow = prev[i], prev[i + 1]
                if p_fast is None or p_slow is None:
                    continue
                fast, slow = values[i], values[i + 1]
                if _crossed_over(p_fast, p_slow, fast, slow):
                    events.append((i, "enter"))
                elif _crossed_under(p_fast, p_slow, fast, slow):
                    events.append((i, "exit"))

        self._prev_values = values
        if not trade:
            return None
        return events

    def _leg_multiplier(self) -> float:
        return 1.0 / float(self._enabled_pairs)

    def _enter_leg(
        self,
        leg_index: int,
        price: float,
        prior_legs: tuple[tuple[str, float], ...],
    ) -> tuple[str, float] | None:
        """Submit one sized leg; return its order id and submitted notional."""
        assert self.instrument is not None
        quantity = self._qty(price, self._leg_multiplier(), prior_legs)
        if quantity is None:
            return None
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self._leg_active[leg_index] = True
        self._leg_qty[leg_index] = float(quantity)
        return str(order.client_order_id), float(quantity) * price * float(self.instrument.multiplier)

    def _exit_leg(self, leg_index: int) -> None:
        """Sell this leg's submitted quantity reduce-only, capped by the actual position."""
        assert self.instrument is not None
        leg_qty = self._leg_qty[leg_index]
        self._leg_active[leg_index] = False
        self._leg_qty[leg_index] = 0.0
        if not self.portfolio.is_net_long(self.config.instrument_id):
            return
        if not any(self._leg_active):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        reduce_qty = min(float(positions[0].quantity), leg_qty)
        if reduce_qty <= 0.0:
            return
        try:
            qty = self.instrument.make_qty(reduce_qty, round_down=True)
        except ValueError:
            return
        if qty.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _reset_legs(self) -> None:
        self._leg_active = [False] * PAIR_COUNT
        self._leg_qty = [0.0] * PAIR_COUNT

    def _untracked_position(self) -> bool:
        """True when a position is open but no leg owns it (e.g. after a restart)."""
        if any(self._leg_active):
            return False
        return bool(self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ))

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        for position in positions:
            average = float(position.avg_px_open)
            if average > 0.0 and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
        return False

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._reset_legs()
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _qty(
        self,
        price: float,
        size_multiplier: float = 1.0,
        prior_legs: tuple[tuple[str, float], ...] = (),
    ):
        """Size one leg from the Runtime snapshot plus this bar's earlier legs.

        Earlier same-bar legs are excluded from the snapshot and added back explicitly at
        their submitted notional so each leg is counted exactly once.
        """
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            excluded = {"exclude_order_ids": tuple(key for key, _ in prior_legs)} if prior_legs else {}
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
                **excluded,
            )
            reserved = snapshot.reserved_open_order_exposure + sum(n for _, n in prior_legs)
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                strategy_size_multiplier=size_multiplier,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "strategy_size_multiplier": size_multiplier,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for ema in self._emas:
            ema.reset()
        self._prev_values = [None] * EMA_COUNT
        self._reset_legs()
        self._exit_pending = False
