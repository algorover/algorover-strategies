from __future__ import annotations

from collections import deque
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "order-flow-delta-imbalance-bracket-flip"


class OrderFlowDeltaImbalanceBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    delta_threshold: PositiveFloat = 100.0
    imbalance_ratio: PositiveFloat = 3.0
    stacked_imbalance_bars: PositiveInt = 2
    lookback: PositiveInt = 40
    stop_loss_pct: PositiveFloat = 0.5
    take_profit_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class OrderFlowDeltaImbalanceBracketFlip(Strategy):
    """K-line order-flow delta imbalance entries with percent brackets.

    FMZ index 3964 (Multi-Indicator-Integrated-Order-Flow-Trading-Automation-
    Equilibrium-Strategy-System.md). Long on stacked buy imbalance plus micro-buy
    reversal and positive delta, or absorption with positive delta; short mirrored.
    Pine tick brackets converted to entry-price percent (B-class). Source ``period: 2d``
    (Binance no 2d) → ``1-DAY-LAST-EXTERNAL``; ``lookback`` rescaled 20→40.
    2026-08-18: dropped global lookback gate so stacked-imbalance entries match Pine.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The percent bracket (the source
    loss exit) is armed from the signal close when the entry is submitted; a bracket
    hit, or a position with no armed bracket or no strategy position record (e.g.
    after a restart), cancels open orders and closes reduce-only, latched until
    actually flat with nothing pending.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    unarmed-position protection and exit latch.
    """

    def __init__(self, config: OrderFlowDeltaImbalanceBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.lookback)
        self._volumes: deque[float] = deque(maxlen=lb + 2)
        self._micro_volumes: deque[float] = deque(maxlen=3)
        self._stacked_imbalance = 0
        self._prev_volume = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._exit_hit(high, low, is_long=is_long)
        signals = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        up_vol = volume if close > open_px else 0.0
        down_vol = volume if close < open_px else 0.0
        delta = up_vol - down_vol
        ratio = float(self.config.imbalance_ratio)
        if up_vol > down_vol * ratio:
            imbalance = 1
        elif down_vol > up_vol * ratio:
            imbalance = -1
        else:
            imbalance = 0
        if imbalance != 0:
            prev_sign = 0 if self._stacked_imbalance == 0 else (
                1 if self._stacked_imbalance > 0 else -1
            )
            if imbalance == prev_sign:
                self._stacked_imbalance += imbalance
            else:
                self._stacked_imbalance = imbalance
        else:
            self._stacked_imbalance = 0
        self._micro_volumes.append(volume)
        micro_buy = (
            len(self._micro_volumes) == self._micro_volumes.maxlen
            and volume <= min(self._micro_volumes)
            and delta < 0.0
        )
        micro_sell = (
            len(self._micro_volumes) == self._micro_volumes.maxlen
            and volume >= max(self._micro_volumes)
            and delta > 0.0
        )
        stack_need = int(self.config.stacked_imbalance_bars)
        long_support = self._stacked_imbalance >= stack_need and imbalance == 1
        short_resistance = self._stacked_imbalance <= -stack_need and imbalance == -1
        prev_volume = self._prev_volume
        self._volumes.append(volume)
        absorption = False
        if prev_volume > 0.0 and len(self._volumes) >= int(self.config.lookback):
            window = list(self._volumes)[-int(self.config.lookback) :]
            absorption = min(window) == prev_volume and volume > prev_volume * 2.0
        self._prev_volume = volume
        if not trade:
            return None
        threshold = float(self.config.delta_threshold)
        long_sig = (
            (long_support and micro_buy and delta > threshold)
            or (absorption and delta > threshold)
        )
        short_sig = (
            (short_resistance and micro_sell and delta < -threshold)
            or (absorption and delta < -threshold)
        )
        return long_sig, short_sig

    def _set_brackets(self, entry: float, *, long: bool) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        if long:
            self._stop_price = entry * (1.0 - sl)
            self._take_profit_price = entry * (1.0 + tp)
        else:
            self._stop_price = entry * (1.0 + sl)
            self._take_profit_price = entry * (1.0 - tp)

    def _exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if (
            self._strategy_position() is None
            or self._stop_price <= 0.0
            or self._take_profit_price <= 0.0
        ):
            # No strategy record or no armed bracket (e.g. restart): exit rather than hold.
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _clear_exit_state(self) -> None:
        self._clear_brackets()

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
        self._clear_exit_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _strategy_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._set_brackets(price, long=side == OrderSide.BUY)

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._volumes.clear()
        self._micro_volumes.clear()
        self._stacked_imbalance = 0
        self._prev_volume = 0.0
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
