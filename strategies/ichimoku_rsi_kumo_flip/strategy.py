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

STRATEGY_SLUG = "ichimoku-rsi-kumo-flip"


class _DonchianMid:
    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (min(self._lows) + max(self._highs)) / 2.0

    @property
    def initialized(self) -> bool:
        return self.value is not None


class _WilderRsi:
    def __init__(self, length: int = 14) -> None:
        self.length = length
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._prev_close: float | None = None
        self.value = 50.0
        self._rs_value = 1.0
        self.initialized = False
        self._count = 0

    def update(self, close: float) -> None:
        if self._prev_close is None:
            self._prev_close = close
            return
        change = close - self._prev_close
        gain = change if change >= 0.0 else 0.0
        loss = -change if change < 0.0 else 0.0
        if self._avg_gain is None:
            self._avg_gain = gain
            self._avg_loss = loss
        else:
            length = float(self.length)
            self._avg_gain = (self._avg_gain * (length - 1.0) + gain) / length
            self._avg_loss = (self._avg_loss * (length - 1.0) + loss) / length
        self._prev_close = close
        self._count += 1
        if self._avg_loss == 0.0:
            self.value = 100.0
            self._rs_value = float("inf")
        elif self._avg_gain == 0.0:
            self.value = 0.0
            self._rs_value = 0.0
        else:
            self._rs_value = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + self._rs_value))
        self.initialized = self._count >= self.length


class IchimokuRsiKumoFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_heikin_ashi: bool = True
    tenkan_period: PositiveInt = 20
    kijun_period: PositiveInt = 50
    senkou_b_period: PositiveInt = 120
    chikou_offset: PositiveInt = 30
    senkou_offset: PositiveInt = 30
    rsi_length: PositiveInt = 14
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.41
    warmup_days: PositiveInt = 90


class IchimokuRsiKumoFlip(Strategy):
    """Ichimoku cloud + RSI + chikou momentum flip.

    FMZ index 5652 (Oscillating-Long-Short-RSI-Crypto-Switching-Strategy.md).
    Single-instrument Pine (title "换币" is marketing only). Bullish when tenkan>kijun,
    ``mom(haClose, 29) > 0``, price above delayed kumo, ``rsi > 50``; bearish mirror
    with executable Pine bug ``rsi_bearish = rs < 50``. Source ``period: 3m`` →
    ``3-MINUTE-LAST-EXTERNAL``. Fix 2026-08-21: tenkan/kijun/senkouB use regular
    high/low like Pine ``middle(len)``; HA open uses prior HA open/close.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. The added
    ``stop_loss_pct`` is checked from the actual average fill on completed bars;
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuRsiKumoFlipConfig) -> None:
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
        self._tenkan = _DonchianMid(int(config.tenkan_period))
        self._kijun = _DonchianMid(int(config.kijun_period))
        self._senkou_b = _DonchianMid(int(config.senkou_b_period))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._prev_ha_open: float | None = None
        self._prev_ha_close: float | None = None
        self._ha_close_history: deque[float] = deque(maxlen=int(config.chikou_offset) + 2)
        self._senkou_a_history: deque[float] = deque(maxlen=int(config.senkou_offset) + 2)
        self._senkou_b_history: deque[float] = deque(maxlen=int(config.senkou_offset) + 2)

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
        state = self._advance(bar, trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if state["close_long"] and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if state["close_short"] and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False

        if self._has_pending():
            return

        if state["bullish"] and self.config.allow_long and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif state["bearish"] and self.config.allow_short and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _heikin_ashi_close(self, bar: Bar) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if not self.config.use_heikin_ashi:
            return close
        ha_close = (open_price + high + low + close) / 4.0
        if self._prev_ha_open is None or self._prev_ha_close is None:
            ha_open = (open_price + close) / 2.0
        else:
            ha_open = (self._prev_ha_open + self._prev_ha_close) / 2.0
        self._prev_ha_open = ha_open
        self._prev_ha_close = ha_close
        return ha_close

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        ha_close = self._heikin_ashi_close(bar)
        self._tenkan.update(high, low)
        self._kijun.update(high, low)
        self._senkou_b.update(high, low)
        self._rsi.update(ha_close)

        if (
            not self._tenkan.initialized
            or not self._kijun.initialized
            or not self._senkou_b.initialized
            or not self._rsi.initialized
        ):
            return None

        tenkan = self._tenkan.value
        kijun = self._kijun.value
        senkou_a = (tenkan + kijun) / 2.0
        senkou_b_val = self._senkou_b.value
        self._senkou_a_history.append(senkou_a)
        self._senkou_b_history.append(senkou_b_val)
        self._ha_close_history.append(ha_close)

        offset = int(self.config.senkou_offset) - 1
        chikou_len = int(self.config.chikou_offset) - 1
        if len(self._senkou_a_history) <= offset or len(self._ha_close_history) <= chikou_len + 1:
            return None

        ss_high = max(self._senkou_a_history[-(offset + 1)], self._senkou_b_history[-(offset + 1)])
        ss_low = min(self._senkou_a_history[-(offset + 1)], self._senkou_b_history[-(offset + 1)])
        mom = ha_close - self._ha_close_history[-(chikou_len + 1)]

        bullish = (
            tenkan > kijun
            and mom > 0.0
            and ha_close > ss_high
            and self._rsi.value > 50.0
        )
        bearish = (
            tenkan < kijun
            and mom < 0.0
            and ha_close < ss_low
            and self._rsi._rs_value < 50.0  # Pine typo: rs not rsi
        )

        if not trade:
            return None
        return {
            "bullish": bullish,
            "bearish": bearish,
            "close_long": bearish and not self.config.allow_short,
            "close_short": bullish and not self.config.allow_long,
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

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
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
        self._tenkan = _DonchianMid(int(self.config.tenkan_period))
        self._kijun = _DonchianMid(int(self.config.kijun_period))
        self._senkou_b = _DonchianMid(int(self.config.senkou_b_period))
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._prev_ha_open = None
        self._prev_ha_close = None
        self._ha_close_history.clear()
        self._senkou_a_history.clear()
        self._senkou_b_history.clear()
        self._pending_reversal = None
        self._exit_pending = False
