from __future__ import annotations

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


def _pine_random(seed: int, lo: float, hi: float) -> float:
    x = (int(seed) * 1103515245 + 12345) & 0x7fffffff
    return lo + (hi - lo) * (x / 0x7fffffff)


STRATEGY_SLUG = "random-coin-flip-bracket"


class RandomCoinFlipBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    max_bars_between_flips: PositiveInt = 25
    risk_pct: PositiveFloat = 5.0
    risk_reward_ratio: PositiveFloat = 1.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RandomCoinFlipBracket(Strategy):
    """Deterministic coin-flip entries with percent risk brackets.

    FMZ index 3696 (Quantitative-Trading-Strategy-Based-on-Random-Numbers.md).
    After a random bar gap, flip a coin label; next bar enter long if label >= 5 else
    short. Brackets from prior close: risk ``risk_pct`` and RR ``risk_reward_ratio``.
    Pine ``random()`` replaced by deterministic bar-timestamp hashing for reproducible
    backtests. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-17: defer entry to bar after ``flip`` arms (``flip[1]`` /
    ``coinLabel[1]``), matching Pine bar sequencing.

    Changelog 2026-09-26 (Strategy Refactor V3): opening orders go only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot
    (replacing the ``notional_fraction`` balance allocation); one netting position,
    entries only when flat. The ``risk_pct`` bracket stop is the loss exit; every bracket
    exit latches (cancel open orders, keep closing reduce-only until flat with nothing
    pending). An open position without bracket state (for example after a restart)
    rebuilds the bracket from ``avg_px_open`` and marks the deal live. A live-bar entry
    that is not submitted (sizing rejected, pending orders or exit in progress) clears
    the deal flag instead of leaving the coin-flip cycle stuck.
    """

    def __init__(self, config: RandomCoinFlipBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.risk_pct < 100.0:
            raise ValueError("risk_pct must be at least 0.1 and below 100")
        if config.risk_pct * config.risk_reward_ratio >= 100.0:
            raise ValueError("risk_pct x risk_reward_ratio must be below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars_between_flips = int(config.max_bars_between_flips)
        self._bars_since_flip = 0
        self._flip = True
        self._prev_flip = False
        self._arm_coin_label = 0.0
        self._pos_live = False
        self._target_price = 0.0
        self._stop_price = 0.0
        self._bar_index = 0
        self._prev_close: float | None = None
        self._exit_pending = False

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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        self._bar_index += 1
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        self._prev_close = close

        is_long = False
        is_short = False
        if self.portfolio is not None:
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exiting = False
        if trade and in_position:
            # Any open position is a live deal (restart-safe; no second entry).
            self._pos_live = True
        if trade and (self._exit_pending or (in_position and self._bracket_hit(high, low, is_long=is_long))):
            self._pos_live = False
            self._target_price = self._stop_price = 0.0
            exiting = self._latch_exit(in_position)
            is_long = is_short = in_position = False
        elif not trade and (is_long or is_short):
            stopped = False
            if is_long:
                stopped = low <= self._stop_price or high >= self._target_price
            else:
                stopped = high >= self._stop_price or low <= self._target_price
            if stopped:
                self._pos_live = False
                self._target_price = self._stop_price = 0.0
                is_long = is_short = False

        enter_long = False
        enter_short = False
        if self._prev_flip and not self._pos_live and prev_close is not None:
            self._flip = False
            max_bars = int(self.config.max_bars_between_flips)
            self._bars_between_flips = int(
                round(_pine_random(bar.ts_event + 1, 3.0, float(max_bars))),
            )
            self._bars_since_flip = 0
            self._pos_live = True
            if self._arm_coin_label >= 5.0:
                enter_long = True
            else:
                enter_short = True

        if not self._pos_live and self._bars_since_flip > self._bars_between_flips:
            self._flip = True
            self._arm_coin_label = _pine_random(bar.ts_event, 1.0, 10.0)
            self._bars_since_flip = 0

        if not self._flip:
            self._bars_since_flip += 1

        self._prev_flip = self._flip

        if not trade:
            return
        if not (enter_long or enter_short):
            return
        entry = prev_close if prev_close is not None else close
        side = OrderSide.BUY if enter_long else OrderSide.SELL
        if exiting or in_position or self._has_pending() or not self._enter(side, close):
            # The entry was not submitted: do not leave the deal flagged live forever.
            self._pos_live = False
            self._target_price = self._stop_price = 0.0
            return
        self._set_brackets(entry, long=enter_long)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent risk bracket; a position without bracket state rebuilds it from avg_px_open."""
        if self._stop_price <= 0.0 or self._target_price <= 0.0:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not positions or float(positions[0].avg_px_open) <= 0.0:
                # Net position without a strategy position record: exit, never hold unprotected.
                return True
            self._set_brackets(float(positions[0].avg_px_open), long=is_long)
        if is_long:
            return low <= self._stop_price or high >= self._target_price
        return high >= self._stop_price or low <= self._target_price

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _set_brackets(self, entry: float, *, long: bool) -> None:
        risk = float(self.config.risk_pct) / 100.0
        rr = float(self.config.risk_reward_ratio)
        if long:
            self._target_price = entry * (1.0 + risk * rr)
            self._stop_price = entry * (1.0 - risk)
        else:
            risk_sdec = 1.0 - (risk * rr)
            self._target_price = entry * risk_sdec
            self._stop_price = entry * (1.0 + risk)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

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
        self._bars_between_flips = int(self.config.max_bars_between_flips)
        self._bars_since_flip = 0
        self._flip = True
        self._prev_flip = False
        self._arm_coin_label = 0.0
        self._pos_live = False
        self._target_price = self._stop_price = 0.0
        self._bar_index = 0
        self._prev_close = None
