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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-keltner-cloud-breakout"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def donchian_mid(highs: list[float], lows: list[float], period: int) -> float:
    return (max(highs[-period:]) + min(lows[-period:])) / 2.0


class IchimokuKeltnerCloudBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    keltner_length: PositiveInt = 18
    keltner_mult: PositiveFloat = 1.8
    use_true_range: bool = True
    conversion_periods: PositiveInt = 15
    base_periods: PositiveInt = 35
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.41
    warmup_days: PositiveInt = 90


class IchimokuKeltnerCloudBreakout(Strategy):
    """Ichimoku TK filter with Keltner channel stop-breakout entries.

    FMZ index 3246 (Integrated-Ichimoku-Keltner-Trading-System-Based-on-Moving-Average-Strategy.md).
    Long when close above Keltner upper and conversion above base; stop entry at signal-bar
    high plus tick (market if already touched). Short symmetric at lower band. Closes long
    on TK crossunder with close below lower; closes short on TK crossover with close above
    upper. Ichimoku ATR cloud bands are plot-only. Source ``period: 1h``.
  2026-08-14: initial port; stop entries approximated via high/low touch.
  2026-08-14: evaluate armed stop fill before mid cancel (cancel skipped stop hits).

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. At most one
    opening is issued per bar (a second armed-stop touch on the same bar only
    updates the armed state). The added ``stop_loss_pct`` is checked from the
    actual average fill on completed bars; a breach cancels orders and latches
    reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuKeltnerCloudBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        klen = int(config.keltner_length)
        base_len = int(config.base_periods)
        cap = max(klen, base_len) + 4
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._closes: deque[float] = deque(maxlen=klen + 2)
        self._ranges: deque[float] = deque(maxlen=klen)
        self._prev_close: float | None = None
        self._prev_conversion: float | None = None
        self._prev_base: float | None = None
        self._cross_b_cond = False
        self._cross_s_cond = False
        self._bprice: float | None = None
        self._sprice: float | None = None
        self._armed_long_stop: float | None = None
        self._armed_short_stop: float | None = None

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        snap = self._update_state(bar)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if snap is None:
            return

        close = snap["close"]
        high = snap["high"]
        low = snap["low"]
        upper = snap["upper"]
        lower = snap["lower"]
        ma = snap["ma"]
        conversion = snap["conversion"]
        base = snap["base"]
        long_cond = snap["long_cond"]
        short_cond = snap["short_cond"]
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._has_pending():
            return

        # Pine order: entries then closes.
        cross_upper = close > upper
        cross_lower = close < lower
        tick = float(self.instrument.price_increment)

        if cross_upper:
            self._cross_b_cond = True
            self._bprice = high + tick
        if cross_lower:
            self._cross_s_cond = True
            self._sprice = low - tick

        if cross_upper and conversion > base and self.config.allow_long:
            self._armed_long_stop = high + tick

        if cross_lower and conversion < base and self.config.allow_short:
            self._armed_short_stop = low - tick

        opened = False
        if self._armed_long_stop is not None and high >= self._armed_long_stop and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
            opened = True
            self._armed_long_stop = None
            self._cross_b_cond = False
            self._bprice = None
        elif self._cross_b_cond and close < ma:
            self._cross_b_cond = False
            self._armed_long_stop = None
            self._bprice = None

        if self._armed_short_stop is not None and low <= self._armed_short_stop and not is_short:
            if opened:
                pass  # one opening per bar; the long side already acted on this bar
            elif is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)
            self._armed_short_stop = None
            self._cross_s_cond = False
            self._sprice = None
        elif self._cross_s_cond and close > ma:
            self._cross_s_cond = False
            self._armed_short_stop = None
            self._sprice = None

        if is_long and short_cond and close < lower:
            if self._pending_reversal is None:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._armed_long_stop = None
        elif is_short and long_cond and close > upper:
            if self._pending_reversal is None:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._armed_short_stop = None

    def _update_state(self, bar: Bar) -> dict[str, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        klen = int(self.config.keltner_length)
        conv_len = int(self.config.conversion_periods)
        base_len = int(self.config.base_periods)

        if self._prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        range_val = tr if self.config.use_true_range else high - low

        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._ranges.append(range_val)
        self._prev_close = close

        if len(self._closes) < klen or len(self._highs) < base_len:
            return None

        closes = list(self._closes)
        ma = sum(closes[-klen:]) / klen
        rangema = sum(self._ranges) / len(self._ranges)
        upper = ma + rangema * float(self.config.keltner_mult)
        lower = ma - rangema * float(self.config.keltner_mult)

        highs = list(self._highs)
        lows = list(self._lows)
        conversion = donchian_mid(highs, lows, conv_len)
        base = donchian_mid(highs, lows, base_len)

        prev_conversion = self._prev_conversion
        prev_base = self._prev_base
        long_cond = False
        short_cond = False
        if prev_conversion is not None and prev_base is not None:
            long_cond = crossed_over(prev_conversion, prev_base, conversion, base)
            short_cond = crossed_under(prev_conversion, prev_base, conversion, base)

        self._prev_conversion = conversion
        self._prev_base = base

        return {
            "close": close,
            "high": high,
            "low": low,
            "upper": upper,
            "lower": lower,
            "ma": ma,
            "conversion": conversion,
            "base": base,
            "long_cond": long_cond,
            "short_cond": short_cond,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ V3 order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(
            self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        ) + list(self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id))

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ V3 risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _run_exit_latch(self) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # ------------------------------------------------------------ V3 openings

    def _reverse(self, side: OrderSide, price: float, *, close: bool = True) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        if close:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_reversal = None
        self._enter(*pending)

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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._ranges.clear()
        self._prev_close = None
        self._prev_conversion = None
        self._prev_base = None
        self._cross_b_cond = False
        self._cross_s_cond = False
        self._bprice = None
        self._sprice = None
        self._armed_long_stop = None
        self._armed_short_stop = None
        self._pending_reversal = None
        self._exit_pending = False
