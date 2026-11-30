from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "flawless-victory-strategy"


class FlawlessVictoryStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the three source variants and their fixed signal parameters."""

    instrument_id: InstrumentId
    bar_type: BarType
    version_1_enabled: bool = True
    version_2_enabled: bool = False
    version_3_enabled: bool = False
    rsi_length: PositiveInt = 14
    mfi_length: PositiveInt = 14
    bb_length_v1: PositiveInt = 20
    bb_length_v2: PositiveInt = 17
    bb_multiplier: PositiveFloat = 1.0
    rsi_buy_threshold_v1: PositiveFloat = 42.0
    rsi_sell_threshold_v1: PositiveFloat = 70.0
    rsi_buy_threshold_v2: PositiveFloat = 42.0
    rsi_sell_threshold_v2: PositiveFloat = 76.0
    mfi_buy_threshold_v3: PositiveFloat = 60.0
    rsi_sell_threshold_v3: PositiveFloat = 65.0
    mfi_sell_threshold_v3: PositiveFloat = 64.0
    v2_stop_loss_pct: PositiveFloat = 6.604
    v2_take_profit_pct: PositiveFloat = 2.328
    v3_stop_loss_pct: PositiveFloat = 8.882
    v3_take_profit_pct: PositiveFloat = 2.317
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class FlawlessVictoryStrategy(Strategy):
    """Run the source long-only Bollinger, RSI, and MFI strategy variants.

    All enabled variants share one long position: a new entry is only submitted while
    not long and with no open or in-flight orders, so the topology is a single leg.
    Entries are sized only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1 HYPE maps to ``order_fraction``).
    Version 2/3 keep their source percentage bracket. The added ``stop_loss_pct`` loss
    exit (not in the source) is checked on every completed bar from the actual average
    entry price for any variant, including a position found after a restart without
    bracket state, and latches (cancel open orders, keep closing reduce-only) until flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: FlawlessVictoryStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("stop_loss_pct", "v2_stop_loss_pct", "v3_stop_loss_pct"):
            if not 0.1 <= getattr(config, name) < 100:
                raise ValueError(f"{name} must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=max(config.bb_length_v1, config.bb_length_v2))
        self._positive_money_flow: deque[float] = deque(maxlen=config.mfi_length)
        self._negative_money_flow: deque[float] = deque(maxlen=config.mfi_length)
        self._previous_hlc3: float | None = None
        self._previous_close: float | None = None
        self._rsi_avg_gain: float | None = None
        self._rsi_avg_loss: float | None = None
        self._rsi_seed_gains: list[float] = []
        self._rsi_seed_losses: list[float] = []
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        values = self._update_indicators(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(is_long):
                return
            is_long = False
        if values is None:
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        buy_signal, sell_signal, protected_version = self._signals(*values)
        if sell_signal and is_long:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not buy_signal or is_long:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        self._submit_long(bar.close.as_double(), protected_version)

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

    def _stop_hit(self, low: float) -> bool:
        """Return True when a completed bar breaches stop_loss_pct from the average fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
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

    def _update_indicators(
        self,
        bar: Bar,
    ) -> tuple[float, float, float, float, float, float, float] | None:
        """Return close, RSI, MFI, and both band pairs after updating one bar."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        hlc3 = (high + low + close) / 3.0

        self._update_rsi(close)
        positive_flow = 0.0
        negative_flow = 0.0
        if self._previous_hlc3 is not None:
            if hlc3 > self._previous_hlc3:
                positive_flow = volume * hlc3
            elif hlc3 < self._previous_hlc3:
                negative_flow = volume * hlc3
        self._positive_money_flow.append(positive_flow)
        self._negative_money_flow.append(negative_flow)
        self._previous_hlc3 = hlc3
        self._closes.append(close)

        rsi = self._current_rsi()
        if rsi is None or len(self._positive_money_flow) < self.config.mfi_length:
            return None
        bands_v1 = self._bollinger(self.config.bb_length_v1)
        bands_v2 = self._bollinger(self.config.bb_length_v2)
        if bands_v1 is None or bands_v2 is None:
            return None
        mfi = self._ratio_rsi(sum(self._positive_money_flow), sum(self._negative_money_flow))
        return close, rsi, mfi, bands_v1[0], bands_v1[1], bands_v2[0], bands_v2[1]

    def _update_rsi(self, close: float) -> None:
        """Update Wilder averages with Pine-compatible SMA seeding."""
        previous_close = self._previous_close
        self._previous_close = close
        if previous_close is None:
            return
        change = close - previous_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        length = self.config.rsi_length
        if self._rsi_avg_gain is None or self._rsi_avg_loss is None:
            self._rsi_seed_gains.append(gain)
            self._rsi_seed_losses.append(loss)
            if len(self._rsi_seed_gains) == length:
                self._rsi_avg_gain = sum(self._rsi_seed_gains) / length
                self._rsi_avg_loss = sum(self._rsi_seed_losses) / length
            return
        self._rsi_avg_gain = (self._rsi_avg_gain * (length - 1) + gain) / length
        self._rsi_avg_loss = (self._rsi_avg_loss * (length - 1) + loss) / length

    def _current_rsi(self) -> float | None:
        if self._rsi_avg_gain is None or self._rsi_avg_loss is None:
            return None
        return self._ratio_rsi(self._rsi_avg_gain, self._rsi_avg_loss)

    @staticmethod
    def _ratio_rsi(upper: float, lower: float) -> float:
        """Return the RSI-style ratio used by both source indicators."""
        if lower == 0.0:
            return 100.0
        if upper == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + upper / lower)

    def _bollinger(self, length: int) -> tuple[float, float] | None:
        """Return upper and lower bands using population standard deviation."""
        if len(self._closes) < length:
            return None
        values = list(self._closes)[-length:]
        mean = sum(values) / length
        variance = sum((value - mean) ** 2 for value in values) / length
        deviation = self.config.bb_multiplier * sqrt(variance)
        return mean + deviation, mean - deviation

    def _signals(
        self,
        close: float,
        rsi: float,
        mfi: float,
        upper_v1: float,
        lower_v1: float,
        upper_v2: float,
        lower_v2: float,
    ) -> tuple[bool, bool, int]:
        """Return buy, sell, and the protected source version selected for entry."""
        buy_v1 = self.config.version_1_enabled and close < lower_v1 and rsi > self.config.rsi_buy_threshold_v1
        sell_v1 = self.config.version_1_enabled and close > upper_v1 and rsi > self.config.rsi_sell_threshold_v1
        buy_v2 = self.config.version_2_enabled and close < lower_v2 and rsi > self.config.rsi_buy_threshold_v2
        sell_v2 = self.config.version_2_enabled and close > upper_v2 and rsi > self.config.rsi_sell_threshold_v2
        buy_v3 = self.config.version_3_enabled and close < lower_v1 and mfi < self.config.mfi_buy_threshold_v3
        sell_v3 = (
            self.config.version_3_enabled
            and close > upper_v1
            and rsi > self.config.rsi_sell_threshold_v3
            and mfi > self.config.mfi_sell_threshold_v3
        )
        protected_version = 2 if buy_v2 else 3 if buy_v3 else 0
        return buy_v1 or buy_v2 or buy_v3, sell_v1 or sell_v2 or sell_v3, protected_version

    @staticmethod
    def _risk_prices(close: float, stop_loss_pct: float, take_profit_pct: float) -> tuple[float, float]:
        """Return the source long stop-loss and take-profit prices."""
        return close * (1.0 - stop_loss_pct / 100.0), close * (1.0 + take_profit_pct / 100.0)

    def _submit_long(self, close: float, protected_version: int) -> None:
        """Submit one long entry, optionally with source percentage protection."""
        assert self.instrument is not None
        if protected_version == 0:
            quantity = self._qty(close)
            if quantity is None:
                return
            order = self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
            self.submit_order(order)
            return

        if protected_version == 2:
            stop_pct = self.config.v2_stop_loss_pct
            take_profit_pct = self.config.v2_take_profit_pct
        else:
            stop_pct = self.config.v3_stop_loss_pct
            take_profit_pct = self.config.v3_take_profit_pct
        stop_price, take_profit_price = self._risk_prices(close, stop_pct, take_profit_pct)
        try:
            stop_trigger = self.instrument.make_price(stop_price)
            take_profit = self.instrument.make_price(take_profit_price)
        except ValueError:
            self.log.warning("Protection prices are invalid for the instrument")
            return
        quantity = self._qty(close)
        if quantity is None:
            return

        # The list contains a market entry and its linked stop-loss and take-profit orders.
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            entry_order_type=OrderType.MARKET,
            sl_trigger_price=stop_trigger,
            tp_price=take_profit,
            tp_post_only=False,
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
        self._closes.clear()
        self._positive_money_flow.clear()
        self._negative_money_flow.clear()
        self._previous_hlc3 = None
        self._previous_close = None
        self._rsi_avg_gain = None
        self._rsi_avg_loss = None
        self._rsi_seed_gains.clear()
        self._rsi_seed_losses.clear()
        self._exit_pending = False
