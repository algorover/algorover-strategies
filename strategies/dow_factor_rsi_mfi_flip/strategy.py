from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "dow-factor-rsi-mfi-flip"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def pine_rma(prev: float | None, value: float, length: int) -> float:
    if prev is None:
        return value
    return (value + (length - 1) * prev) / length


def pine_rsi_rma(prev_up: float | None, prev_dn: float | None, src: float, prev_src: float, length: int) -> float:
    up = max(src - prev_src, 0.0)
    dn = max(prev_src - src, 0.0)
    avg_up = pine_rma(prev_up, up, length)
    avg_dn = pine_rma(prev_dn, dn, length)
    if avg_dn == 0.0:
        return 100.0
    rs = avg_up / avg_dn
    return 100.0 - 100.0 / (1.0 + rs)


def ema_last(values: tuple[float, ...], length: int) -> float:
    ema = values[0]
    multiplier = 2.0 / (length + 1.0)
    for value in values[1:]:
        ema = (value - ema) * multiplier + ema
    return ema


def pearson_corr(
    xs: tuple[float, ...],
    ys: tuple[float, ...],
    ema_x: float,
    ema_y: float,
) -> float:
    isum = sum((x - ema_x) * (y - ema_y) for x, y in zip(xs, ys))
    isumsq1 = sum((x - ema_x) ** 2 for x in xs)
    isumsq2 = sum((y - ema_y) ** 2 for y in ys)
    denom = sqrt(isumsq1 * isumsq2)
    if denom == 0.0:
        return 0.0
    return isum / denom


class DowFactorRsiMfiFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    method: str = "RSI"
    period: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class DowFactorRsiMfiFlip(Strategy):
    """Dow-factor adjusted RSI/MFI value crossing 50 with stagnant exit.

    FMZ index 3657 (Dow-Theory-based-RSI-MFI-Momentum-Indicator-Strategy.md).
    ``_value`` is Dow-adjusted bull odds; long on ``crossover(_value, 50)``,
    short on ``crossunder(_value, 50)``; close when stagnant odds dominate.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders; it never opens while the opposite position is live. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending. ``on_stop`` now cancels orders
    and closes reduce-only.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit, exit latch and shutdown close.
    Changelog 2026-08-17: initial port; custom Pine RSI/MFI and Pearson dow_coeff.
    """

    def __init__(self, config: DowFactorRsiMfiFlipConfig) -> None:
        super().__init__(config)
        if config.method not in ("RSI", "MFI"):
            raise ValueError("method must be RSI or MFI")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.period)
        self._closes: deque[float] = deque(maxlen=length + 2)
        self._volumes: deque[float] = deque(maxlen=length + 2)
        self._rsi_up: float | None = None
        self._rsi_dn: float | None = None
        self._prev_value: float | None = None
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        exiting = self._exit_pending or stop_hit
        pending = self._has_pending()
        # Source behavior: the indicator does not advance while orders are live.
        signals = None if pending else self._advance(bar, trade=True)
        if exiting:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or pending:
            return
        long_sig, short_sig, stationary = signals
        close = bar.close.as_double()

        if stationary:
            if in_position:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if long_sig == short_sig:
            return
        side = OrderSide.BUY if long_sig else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._volumes.append(volume)
        length = int(self.config.period)
        if len(self._closes) < length + 1:
            return None

        closes = tuple(list(self._closes)[-length:])
        volumes = tuple(list(self._volumes)[-length:])
        ema_close = ema_last(closes, length)
        ema_vol = ema_last(volumes, length)
        dow_coeff = pearson_corr(closes, volumes, ema_close, ema_vol)
        dow_bull = 1.0 + dow_coeff
        dow_bear = 1.0 - dow_coeff

        if self.config.method == "RSI":
            prev_close = self._prev_close if self._prev_close is not None else closes[-2]
            method_val = pine_rsi_rma(self._rsi_up, self._rsi_dn, close, prev_close, length)
            self._rsi_up = pine_rma(self._rsi_up, max(close - prev_close, 0.0), length)
            self._rsi_dn = pine_rma(self._rsi_dn, max(prev_close - close, 0.0), length)
        else:
            upper_s = 0.0
            lower_s = 0.0
            prev_c = self._prev_close
            for c, v in zip(closes, volumes):
                chg = 0.0 if prev_c is None else c - prev_c
                if chg <= 0:
                    upper_s += v * c
                else:
                    lower_s += v * c
                prev_c = c
            if lower_s == 0.0:
                method_val = 100.0
            else:
                rs = upper_s / lower_s
                method_val = 100.0 - 100.0 / (1.0 + rs)

        bull_gross = method_val
        bear_gross = 100.0 - method_val
        stagnant = (bull_gross * bear_gross) / 100.0
        price_bull = bull_gross - stagnant
        price_bear = bear_gross - stagnant
        coeff_price = (stagnant + price_bull + price_bear) / 100.0
        bull = price_bull / coeff_price
        bear = price_bear / coeff_price

        temp_bull = bull * dow_bull
        temp_bear = bear * dow_bear
        coeff_normal = (temp_bull + temp_bear) / 100.0
        value = temp_bull / coeff_normal if coeff_normal != 0.0 else 50.0

        temp_stagnant = (temp_bull * temp_bear) / 100.0
        pure_bull = temp_bull - temp_stagnant
        pure_bear = temp_bear - temp_stagnant
        coeff = (temp_stagnant + pure_bull + pure_bear) / 100.0
        odd_bull = pure_bull / coeff if coeff != 0.0 else 0.0
        odd_bear = pure_bear / coeff if coeff != 0.0 else 0.0
        odd_stagnant = temp_stagnant / coeff if coeff != 0.0 else 0.0
        stationary = odd_stagnant > odd_bull and odd_stagnant > odd_bear

        long_sig = False
        short_sig = False
        if self._prev_value is not None:
            long_sig = crossed_over(self._prev_value, 50.0, value, 50.0)
            short_sig = crossed_under(self._prev_value, 50.0, value, 50.0)

        self._prev_value = value
        self._prev_close = close
        if not trade:
            return (False, False, stationary)
        return long_sig, short_sig, stationary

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
        self._exit_pending = False
        self._deferred_entry = None
        self._closes.clear()
        self._volumes.clear()
        self._rsi_up = None
        self._rsi_dn = None
        self._prev_value = None
        self._prev_close = None
