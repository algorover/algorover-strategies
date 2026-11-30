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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


STRATEGY_SLUG = "frsi-body-reversal-long"


class FrsiBodyReversalLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 7
    rsi_limit: PositiveInt = 30
    rsi_bars: PositiveInt = 1
    body_avg_period: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class FrsiBodyReversalLong(Strategy):
    """Fast RSI oversold plus bear-bar body filter long.

    FMZ index 3521 — Momentum-Reversal-RSI-Strategy.md (Noro FRSI v1.21). Long on
    bear bar when fast RSI stayed below ``rsi_limit`` for ``rsi_bars`` and body
    exceeds EMA(body)/4. Exit on bull bar with RSI above limit and body > EMA/2.
    Long-only (Pine short branch unused). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-14: initial port.

    Managed runtime contract: one long position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (replacing
    the legacy ``notional_fraction``). The source has no price stop, so a
    ``stop_loss_pct`` stop from the actual average fill is checked on completed
    bars; it cancels orders and latches reduce-only closes until actually flat.
    The one-trade flag is set only when an entry is actually submitted and is
    cleared whenever the strategy is flat with no working orders.
    """

    def __init__(self, config: FrsiBodyReversalLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._up_rma: float | None = None
        self._dn_rma: float | None = None
        self._body_ema = ExponentialMovingAverage(int(config.body_avg_period))
        self._dr_window: deque[bool] = deque(maxlen=int(config.rsi_bars))
        self._position_open = False
        self._prev_close: float | None = None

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        loss_stop = is_long and self._loss_stop_hit(
            long=True, high=bar.high.as_double(), low=bar.low.as_double(),
        )
        if self._exit_pending or loss_stop or is_short:
            self._run_exit_latch(is_long, is_short)
            self._position_open = False
            return
        if signals is None:
            return

        close = bar.close.as_double()

        if is_long and signals["exit"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._position_open = False
            return

        if self._has_pending():
            return
        if not is_long:
            # Flat with no working orders: an earlier entry was rejected or denied.
            self._position_open = False

        if signals["entry"] and not is_long and not self._position_open:
            self._position_open = self._enter(close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        bar_dir = 1 if close > open_px else (-1 if close < open_px else 0)
        body = abs(close - open_px)

        change = 0.0 if self._prev_close is None else close - self._prev_close
        self._prev_close = close
        up = change if change > 0.0 else 0.0
        down = -change if change < 0.0 else 0.0
        period = int(self.config.rsi_period)
        self._up_rma = rma_next(self._up_rma, up, period)
        self._dn_rma = rma_next(self._dn_rma, down, period)
        if self._up_rma is None or self._dn_rma is None:
            return None
        if self._dn_rma == 0.0:
            fast_rsi = 100.0
        elif self._up_rma == 0.0:
            fast_rsi = 0.0
        else:
            fast_rsi = 100.0 - (100.0 / (1.0 + self._up_rma / self._dn_rma))

        dn_limit = float(self.config.rsi_limit)
        self._dr_window.append(fast_rsi < dn_limit)
        dn_rsi = len(self._dr_window) == self._dr_window.maxlen and all(self._dr_window)

        self._body_ema.update_raw(body)
        if not self._body_ema.initialized:
            return None
        ema_body = float(self._body_ema.value)

        entry = bar_dir == -1 and dn_rsi and body > ema_body / 4.0
        exit_sig = bar_dir == 1 and fast_rsi > dn_limit and body > ema_body / 2.0
        if not trade:
            return None
        return {"entry": entry, "exit": exit_sig}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    # ------------------------------------------------------------ risk exits

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    def _loss_stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill; fails closed without a fill price."""
        average = self._average_fill()
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        if not self._open_positions():
            self._position_open = False

    def _qty(self, price: float) -> Quantity | None:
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
        self._up_rma = None
        self._dn_rma = None
        self._body_ema.reset()
        self._dr_window.clear()
        self._position_open = False
        self._prev_close = None
        self._exit_pending = False
