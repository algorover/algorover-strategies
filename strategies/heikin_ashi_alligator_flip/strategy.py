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


STRATEGY_SLUG = "heikin-ashi-alligator-flip"


class _HeikinAshiBar:
    def __init__(self) -> None:
        self.prev_ha_open: float | None = None
        self.prev_ha_close: float | None = None
        self.ha_open: float | None = None
        self.ha_close: float | None = None
        self.ha_high: float | None = None
        self.ha_low: float | None = None

    def update(self, open_: float, high: float, low: float, close: float) -> None:
        ha_close = (open_ + high + low + close) / 4.0
        if self.prev_ha_open is None or self.prev_ha_close is None:
            ha_open = (open_ + close) / 2.0
        else:
            ha_open = (self.prev_ha_open + self.prev_ha_close) / 2.0
        ha_high = max(high, ha_open, ha_close)
        ha_low = min(low, ha_open, ha_close)
        self.prev_ha_open = ha_open
        self.prev_ha_close = ha_close
        self.ha_open = ha_open
        self.ha_close = ha_close
        self.ha_high = ha_high
        self.ha_low = ha_low

    def reset(self) -> None:
        self.prev_ha_open = None
        self.prev_ha_close = None
        self.ha_open = None
        self.ha_close = None
        self.ha_high = None
        self.ha_low = None


class _SimpleSma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None
        self.initialized = False

    def update(self, source: float) -> None:
        self._values.append(source)
        if len(self._values) < self.period:
            return
        self.value = sum(self._values) / float(self.period)
        self.initialized = True

    def reset(self) -> None:
        self._values.clear()
        self.value = None
        self.initialized = False


class HeikinAshiAlligatorFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    # Pine defaults 13/8/5 on 4d; remapped to 1h → ×96 (5760/60 min).
    jaw_length: PositiveInt = 1248
    teeth_length: PositiveInt = 768
    lips_length: PositiveInt = 480
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HeikinAshiAlligatorFlip(Strategy):
    """Heikin-Ashi direction with Bill Williams Alligator stack flip.

    FMZ index 4363 (Williams-Alligator-Scalping-Strategy.md). Two consecutive
    bullish/bearish Heikin-Ashi candles plus jaw<teeth<lips (long) or reversed
    (short). Exits when the Alligator stack order breaks. Plot offsets are
    display-only in Pine; conditions use unshifted SMA(hl2). Default TP/SL
    points are zero (disabled). Source ``period: 4d`` (Binance unsupported) →
    ``1-HOUR-LAST-EXTERNAL``; jaw/teeth/lips lengths scaled ×96 to preserve lookback.
    Review 2026-08-19: rescale Alligator lengths after 4d→1h remap (was literal 13/8/5).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HeikinAshiAlligatorFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ha = _HeikinAshiBar()
        self._ha_bull_hist: deque[bool] = deque(maxlen=2)
        self._ha_bear_hist: deque[bool] = deque(maxlen=2)
        self._jaw = _SimpleSma(int(config.jaw_length))
        self._teeth = _SimpleSma(int(config.teeth_length))
        self._lips = _SimpleSma(int(config.lips_length))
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
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()

        if is_long and signals["exit_long"]:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if is_short and signals["exit_short"]:
            self.close_all_positions(trade_id, reduce_only=True)
            return

        if signals["enter_long"] and not is_long:
            side = OrderSide.BUY
        elif signals["enter_short"] and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ha.update(open_px, high, low, close)
        if (
            self._ha.ha_open is None
            or self._ha.ha_close is None
            or self._ha.ha_high is None
            or self._ha.ha_low is None
        ):
            return None

        ha_open = self._ha.ha_open
        ha_close = self._ha.ha_close
        ha_hl2 = (self._ha.ha_high + self._ha.ha_low) / 2.0
        self._ha_bull_hist.append(ha_close > ha_open)
        self._ha_bear_hist.append(ha_close < ha_open)
        self._jaw.update(ha_hl2)
        self._teeth.update(ha_hl2)
        self._lips.update(ha_hl2)

        if not (
            self._jaw.initialized
            and self._teeth.initialized
            and self._lips.initialized
            and len(self._ha_bull_hist) == 2
            and len(self._ha_bear_hist) == 2
        ):
            return None

        jaw = self._jaw.value
        teeth = self._teeth.value
        lips = self._lips.value
        assert jaw is not None and teeth is not None and lips is not None

        bullish_dir = all(self._ha_bull_hist)
        bearish_dir = all(self._ha_bear_hist)
        enter_long = bullish_dir and jaw < teeth and jaw < lips and teeth < lips
        enter_short = bearish_dir and jaw > teeth and jaw > lips and teeth > lips
        exit_long = jaw > teeth or jaw > lips or teeth > lips
        exit_short = jaw < teeth or jaw < lips or teeth < lips

        if not trade:
            return None
        return {
            "enter_long": enter_long,
            "enter_short": enter_short,
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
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
        self._ha.reset()
        self._ha_bull_hist.clear()
        self._ha_bear_hist.clear()
        self._jaw.reset()
        self._teeth.reset()
        self._lips.reset()
        self._exit_pending = False
        self._deferred_entry = None
