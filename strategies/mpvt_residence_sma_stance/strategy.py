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


STRATEGY_SLUG = "mpvt-residence-sma-stance"


def _ohlc4(bar: Bar) -> float:
    high = bar.high.as_double()
    low = bar.low.as_double()
    open_ = bar.open.as_double()
    close = bar.close.as_double()
    return (open_ + high + low + close) / 4.0


class MpvtResidenceSmaStanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    level: float = 0.0
    scale: float = 1.0
    ma_length: PositiveInt = 23
    volume_scale: PositiveFloat = 50000.0
    trade_reverse: bool = False
    warmup_days: PositiveInt = 40
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class MpvtResidenceSmaStance(Strategy):
    """Modified price-volume trend residence vs SMA sticky stance.

    FMZ index 3035 (基于价格量变动的趋势策略Modified-Price-Volume-Trend-Strategy-Based-on-Price-Volume-Changes.md).
    Executable Pine: cumulative MPVT on ohlc4 with ``rV = volume/50000``; ``nRes = Level +
    Scale * xCumPVT``; sticky ``pos`` vs ``sma(nRes, Length)``; ``strategy.entry`` each bar.
    Source backtest ``period: 3h`` is unsupported on Binance — runs on ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). A stance flip closes the open side reduce-only
    first and opens only in ``on_position_closed`` once flat with nothing pending. The
    source has no stop; the added ``stop_loss_pct`` closes when a completed bar breaches
    that distance from the actual average entry (so it also covers a restart); a net
    position without a strategy position record is closed. Risk exits latch until flat
    with nothing pending.
    """

    def __init__(self, config: MpvtResidenceSmaStanceConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_ohlc4: float | None = None
        self._cum_pvt = 0.0
        self._nres_hist: deque[float] = deque(maxlen=int(config.ma_length))
        self._stance = 0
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
            self._advance(bar=data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        direction = self._signal(bar)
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
        if not direction or self._has_pending():
            return

        close = bar.close.as_double()
        if direction == 1 and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif direction == -1 and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _signal(self, bar: Bar) -> int:
        """Return the sticky stance (optionally reversed), or 0 before warm-up."""
        if not self._advance(bar=bar, allow_orders=True):
            return 0
        possig = self._stance
        if self.config.trade_reverse:
            possig = -possig if possig != 0 else 0
        return possig

    def _advance(self, *, bar: Bar, allow_orders: bool) -> bool:
        ohlc4 = _ohlc4(bar)
        if self._prev_ohlc4 is not None and self._prev_ohlc4 > 0.0:
            rv = bar.volume.as_double() / float(self.config.volume_scale)
            self._cum_pvt += rv * (ohlc4 - self._prev_ohlc4) / self._prev_ohlc4
        self._prev_ohlc4 = ohlc4

        n_res = float(self.config.level) + float(self.config.scale) * self._cum_pvt
        self._nres_hist.append(n_res)
        if len(self._nres_hist) < int(self.config.ma_length):
            return False

        ma_res = sum(self._nres_hist) / float(len(self._nres_hist))
        if n_res > ma_res:
            pos = 1
        elif n_res < ma_res:
            pos = -1
        else:
            pos = self._stance
        self._stance = pos
        return allow_orders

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_ohlc4 = None
        self._cum_pvt = 0.0
        self._nres_hist.clear()
        self._stance = 0
        self._exit_pending = False
        self._deferred_entry = None
