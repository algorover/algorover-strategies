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


STRATEGY_SLUG = "noro-trendmaster-channel-rsi-flip"


class _Rma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, sample: float) -> float | None:
        if self.value is None:
            self._seed.append(sample)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            return self.value
        self.value = (self.value * (self._period - 1) + sample) / self._period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class NoroTrendmasterChannelRsiFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_period: PositiveInt = 63
    body_sma_period: PositiveInt = 30
    fast_rsi_period: PositiveInt = 6
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.42


class NoroTrendmasterChannelRsiFlip(Strategy):
    """Noro TrendMaster price channel, fast RSI and body-filter entries.

    FMZ index 5435 (趋势追踪交易策略Trend-Following-Strategy.md). Sticky trend from
    close channel center; long when trend up, fast RSI < 60, body filter, and flat
    or underwater; short mirror with RSI > 40. Source ``period: 3h`` maps to
    ``1-HOUR-LAST-EXTERNAL`` (Binance no 3-HOUR); Pine ``len=21`` → 63 bars,
    body SMA 10 → 30 bars, fast RSI RMA 2 → 6 bars.

    Changelog:
    - 2026-08-21: Trend uses ``center[1]`` via stored previous center/high/low;
      rescale fast RSI RMA 2→6 for 3h→1h remap.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). An opposite signal closes reduce-only first and opens only
    in ``on_position_closed`` once flat with nothing pending. The source has no loss
    exit, so ``stop_loss_pct`` closes when a completed bar breaches that distance from
    the actual average entry (also after a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: NoroTrendmasterChannelRsiFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.channel_period)
        self._closes: deque[float] = deque(maxlen=length)
        self._bodies: deque[float] = deque(maxlen=int(config.body_sma_period))
        rsi_period = int(config.fast_rsi_period)
        self._up_rma = _Rma(rsi_period)
        self._dn_rma = _Rma(rsi_period)
        self._trend = 0
        self._prev_center: float | None = None
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_close: float | None = None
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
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
        if signals["long"] and self.config.allow_long and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signals["short"] and self.config.allow_short and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        nbody = abs(close - open_)
        self._bodies.append(nbody)
        self._closes.append(close)

        if len(self._closes) < int(self.config.channel_period):
            if self._prev_close is not None:
                chg = close - self._prev_close
                self._up_rma.update(max(chg, 0.0))
                self._dn_rma.update(max(-chg, 0.0))
            self._prev_close = close
            return None

        lasthigh = max(self._closes)
        lastlow = min(self._closes)
        center = (lasthigh + lastlow) / 2.0
        prev_center = self._prev_center
        prev_low = self._prev_low
        prev_high = self._prev_high
        if prev_center is not None and prev_low is not None and prev_high is not None:
            if low > center and prev_low > prev_center:
                self._trend = 1
            elif high < center and prev_high < prev_center:
                self._trend = -1
        self._prev_center = center
        self._prev_low = low
        self._prev_high = high

        if self._prev_close is not None:
            chg = close - self._prev_close
            self._up_rma.update(max(chg, 0.0))
            self._dn_rma.update(max(-chg, 0.0))
        self._prev_close = close

        if self._up_rma.value is None or self._dn_rma.value is None:
            return None
        if len(self._bodies) < int(self.config.body_sma_period):
            return None

        fastup = self._up_rma.value
        fastdown = self._dn_rma.value
        if fastdown == 0.0:
            rsi = 100.0
        elif fastup == 0.0:
            rsi = 0.0
        else:
            rsi = 100.0 - (100.0 / (1.0 + fastup / fastdown))

        abody = sum(self._bodies) / len(self._bodies)
        body_ok = nbody > abody / 2.0
        avg_entry = self._average_entry_price()
        up1 = (
            self._trend == 1
            and rsi < 60.0
            and body_ok
            and (avg_entry is None or avg_entry > close)
        )
        dn1 = (
            self._trend == -1
            and rsi > 40.0
            and body_ok
            and (avg_entry is None or avg_entry < close)
        )
        if not trade:
            return None
        return {"long": up1, "short": dn1}

    def _average_entry_price(self) -> float | None:
        if self.cache is None:
            return None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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
        self._closes.clear()
        self._bodies.clear()
        self._up_rma.reset()
        self._dn_rma.reset()
        self._trend = 0
        self._prev_center = None
        self._prev_low = None
        self._prev_high = None
        self._prev_close = None
        self._exit_pending = False
        self._deferred_entry = None
