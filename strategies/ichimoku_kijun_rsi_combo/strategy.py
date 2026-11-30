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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-kijun-rsi-combo"


class IchimokuKijunRsiComboConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 26
    senkou_b_period: PositiveInt = 52
    kijun_slope_lag: PositiveInt = 6
    chikou_lag: PositiveInt = 26
    rsi_period: PositiveInt = 14
    counter_window: PositiveInt = 8
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39
    allow_long: bool = True
    allow_short: bool = False
    warmup_days: PositiveInt = 60


class IchimokuKijunRsiCombo(Strategy):
    """SMA Ichimoku kijun/cloud combo with chikou and Wilder RSI entries (long-only).

    FMZ index 2963 — Ichimoku-Kinko-Hyo-Based-BTC-Trading-Strategy.md. Executable Pine
    builds lines from ``sma((high+low)/2, n)`` (not donchian), uses undelayed cloud
    spans for buy3/sell3, chikou cross vs ``close[26]``, counter gates, and Wilder RSI
    spike filters. Narrative RSI/cloud prose is secondary to the Pine boolean tree.
    Cloud plot offset (+26) is display-only here; signals use contemporaneous spans.
    ``rising``/``falling(Kijun, lag)`` require the current kijun to beat every prior
    lag sample (Pine), not merely differ from ``kijun[lag]``.

    Changelog:
    - 2026-08-12: Fixed kijun slope gate to Pine rising/falling-over-lag semantics.

    Managed runtime contract (V3): one long netting position sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. The
    added ``stop_loss_pct`` is checked from the actual average fill on completed
    bars; a breach cancels orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: IchimokuKijunRsiComboConfig) -> None:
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
        self._tenkan = SimpleMovingAverage(int(config.tenkan_period))
        self._kijun = SimpleMovingAverage(int(config.kijun_period))
        self._senkou_b = SimpleMovingAverage(int(config.senkou_b_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._kijun_hist: deque[float] = deque(maxlen=int(config.kijun_slope_lag) + 1)
        self._closes: deque[float] = deque(maxlen=int(config.chikou_lag) + 2)
        self._rsi_hist: deque[float] = deque(maxlen=6)
        self._prev_close: float | None = None
        self._prev_kijun: float | None = None
        self._buy_counter = -1
        self._sell_counter = -1

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if signals is None or self._has_pending():
            return
        buy_sig, sell_sig = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and sell_sig:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif self.config.allow_long and buy_sig and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hl2 = (high + low) / 2.0
        prev_close = self._prev_close
        prev_kijun = self._prev_kijun
        self._tenkan.update_raw(hl2)
        self._kijun.update_raw(hl2)
        self._senkou_b.update_raw(hl2)
        self._rsi.update_raw(close)
        if (
            not self._tenkan.initialized
            or not self._kijun.initialized
            or not self._senkou_b.initialized
            or not self._rsi.initialized
        ):
            self._prev_close = close
            self._prev_kijun = self._kijun.value if self._kijun.initialized else None
            return None
        kijun = self._kijun.value
        tenkan = self._tenkan.value
        senkou_a = (kijun + tenkan) / 2.0
        senkou_b = self._senkou_b.value
        self._kijun_hist.append(kijun)
        self._closes.append(close)
        self._rsi_hist.append(self._rsi.value)
        if len(self._kijun_hist) < self._kijun_hist.maxlen or len(self._closes) < self._closes.maxlen:
            self._prev_close = close
            self._prev_kijun = kijun
            return None

        # Pine rising/falling(src, n): current strictly >/< each of prior n samples.
        prior_kijun = list(self._kijun_hist)[:-1]
        rising = bool(prior_kijun) and all(kijun > x for x in prior_kijun)
        falling = bool(prior_kijun) and all(kijun < x for x in prior_kijun)
        slope_ok = rising or falling
        cross_up = prev_close is not None and prev_kijun is not None and prev_close <= prev_kijun and close > kijun
        cross_dn = prev_close is not None and prev_kijun is not None and prev_close >= prev_kijun and close < kijun
        buy2 = cross_up and slope_ok
        sell2 = cross_dn and slope_ok
        buy3 = close > senkou_a and close > senkou_b
        sell3 = close < senkou_a and close < senkou_b

        chikou_ref = self._closes[-(int(self.config.chikou_lag) + 1)]
        prev_chikou_ref = self._closes[-(int(self.config.chikou_lag) + 2)]
        buy1 = prev_close is not None and prev_close <= prev_chikou_ref and close > chikou_ref
        sell1 = prev_close is not None and prev_close >= prev_chikou_ref and close < chikou_ref

        rsi = self._rsi.value
        prev_rsi = self._rsi_hist[-2] if len(self._rsi_hist) >= 2 else rsi
        rsi_lag5 = self._rsi_hist[0] if len(self._rsi_hist) == self._rsi_hist.maxlen else rsi
        buy_rsi = prev_rsi <= 40.0 < rsi and close > tenkan and rsi_lag5 < 30.0 and (rsi - prev_rsi) > 5.0
        sell_rsi = prev_rsi >= 60.0 > rsi and close < tenkan and rsi_lag5 > 70.0 and (prev_rsi - rsi) > 5.0

        if buy2 or buy3:
            self._buy_counter = 1
        if self._buy_counter > 0:
            self._buy_counter += 1
        if sell2 or sell3:
            self._buy_counter = -1

        if sell2 or sell3:
            self._sell_counter = 1
        if self._sell_counter > 0:
            self._sell_counter += 1
        if buy2 or buy3:
            self._sell_counter = -1

        window = int(self.config.counter_window)
        sell_sig = sell2 and sell3 or (sell1 and self._buy_counter <= window) or sell_rsi
        buy_sig = buy2 and buy3 or (buy1 and self._sell_counter <= window) or buy_rsi

        self._prev_close = close
        self._prev_kijun = kijun
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    # ------------------------------------------------------------ V3 openings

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._tenkan.reset()
        self._kijun.reset()
        self._senkou_b.reset()
        self._rsi.reset()
        self._kijun_hist.clear()
        self._closes.clear()
        self._rsi_hist.clear()
        self._prev_close = self._prev_kijun = None
        self._buy_counter = self._sell_counter = -1
        self._exit_pending = False
