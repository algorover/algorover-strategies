from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def pfe_stance(
    close: float,
    lag_close: float,
    segment_sum: float,
    *,
    ema_alpha: float,
    buy_band: float,
    sell_band: float,
    ema_prev: float | None,
    previous: int,
) -> tuple[int, float | None]:
    pfe = sqrt((close - lag_close) ** 2 + 100.0)
    if segment_sum == 0.0:
        frac = 0.0
    else:
        ratio = (pfe / segment_sum) * 100.0
        frac = round(ratio) if close - lag_close > 0 else round(-ratio)
    if ema_prev is None:
        ema = frac
    else:
        ema = ema_alpha * frac + (1.0 - ema_alpha) * ema_prev
    if ema < sell_band:
        pos = -1
    elif ema > buy_band:
        pos = 1
    else:
        pos = previous
    return pos, ema


STRATEGY_SLUG = "pfe-band-stance-flip"


class PfeBandStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pfe_length: PositiveInt = 9
    pfe_ema_length: PositiveInt = 5
    pfe_buy_band: float = 50.0
    pfe_sell_band: float = -50.0
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class PfeBandStanceFlip(Strategy):
    """Polarized Fractal Efficiency band sticky stance flip.

    FMZ index 4774 (极化分形效率PFE交易策略Polarized-Fractal-Efficiency-PFE-Trading-Strategy.md).
    Executable Pine: sticky ``pos`` from EMA(xFracEff) vs buy/sell bands; ``strategy.entry``
    long/short each bar on ``possig``. Source ``period: 3m`` → ``3-MINUTE-LAST-EXTERNAL``.
    Managed ``order_fraction`` replaces Pine default sizing.

    Changelog 2026-08-20: initial port; standalone PFE bands (not combo with 123 reversal).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate, percent stop
    from the actual average entry with an exit latch, reduce-only reversals.
    """

    def __init__(self, config: PfeBandStanceFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        pfe_len = int(config.pfe_length)
        self._closes: deque[float] = deque(maxlen=pfe_len + 2)
        self._pfe_segments: deque[float] = deque(maxlen=pfe_len)
        self._pos = 0
        self._pfe_ema: float | None = None
        ema_len = int(config.pfe_ema_length)
        self._pfe_ema_alpha = 2.0 / (ema_len + 1.0)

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
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        possig = self._advance(bar, trade=True)
        if self._risk_exit(bar):
            return
        if possig == 0 or self._has_pending():
            return
        close = bar.close.as_double()
        # Close any opposite position reduce-only first; the new side opens only once flat.
        if possig == 1:
            self._reverse_to(OrderSide.BUY, close)
        elif possig == -1:
            self._reverse_to(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> int:
        close = bar.close.as_double()
        prev_close = self._closes[-1] if self._closes else None
        self._closes.append(close)
        if prev_close is not None:
            self._pfe_segments.append(sqrt((close - prev_close) ** 2 + 1.0))

        pfe_len = int(self.config.pfe_length)
        if len(self._closes) <= pfe_len or len(self._pfe_segments) < pfe_len:
            return 0

        lag_close = self._closes[-(pfe_len + 1)]
        self._pos, self._pfe_ema = pfe_stance(
            close,
            lag_close,
            sum(self._pfe_segments),
            ema_alpha=self._pfe_ema_alpha,
            buy_band=float(self.config.pfe_buy_band),
            sell_band=float(self.config.pfe_sell_band),
            ema_prev=self._pfe_ema,
            previous=self._pos,
        )
        possig = self._pos
        if self.config.trade_reverse and possig != 0:
            possig = -possig
        return possig if trade else 0

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._closes.clear()
        self._pfe_segments.clear()
        self._pos = 0
        self._pfe_ema = None
