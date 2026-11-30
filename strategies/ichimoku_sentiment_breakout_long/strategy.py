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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-sentiment-breakout-long"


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

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class IchimokuSentimentBreakoutLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 27
    base_period: PositiveInt = 78
    senkou_b_period: PositiveInt = 156
    cloud_displacement: PositiveInt = 78
    swing_lookback: PositiveInt = 21
    atr_period: PositiveInt = 42
    atr_multiplier: PositiveFloat = 1.0
    use_take_profit: bool = False
    take_profit_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 120


class IchimokuSentimentBreakoutLong(Strategy):
    """Long-only Ichimoku cloud trend/pamp entries with ATR swing trail.

    FMZ index 3317 (Market-Sentiment-Based-Ichimoku-Breakout-Strategy.md).
    Executable Pine enters long on ``trend`` (TK cross above cloud + momentum) or
    ``pamp`` burst; default ``trailMethod=ATR`` with swing-low minus ATR trail.
    Source backtest ``period: 3h`` remapped to ``1-HOUR-LAST-EXTERNAL`` (Binance
    has no 3h); Ichimoku/ATR lengths scaled x3 for equivalent wall-clock lookback.
    ``useTakeProfit`` default false per Pine inputs.

    Changelog 2026-08-14: cloud edges use ``leadLine[displacement-1]`` indexing;
    pamp adds missing ``signal5``/``signal5b``; ``signal6b`` compares prior close
    to displaced cloud (not raw lead lines).

    Managed runtime contract (V3): one long netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The source
    swing-low ATR trail is the loss exit; it is rebuilt from bar history after a
    restart. A trail (or optional take-profit) exit cancels orders and latches
    reduce-only closes until actually flat, with no entry on that bar.
    """

    def __init__(self, config: IchimokuSentimentBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_multiplier < 0.01:
            raise ValueError("atr_multiplier must be >= 0.01")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._tenkan = _DonchianMid(int(config.conversion_period))
        self._kijun = _DonchianMid(int(config.base_period))
        self._senkou_b = _DonchianMid(int(config.senkou_b_period))
        lag = int(config.cloud_displacement)
        cloud_hist_len = lag + 2
        self._senkou_a_hist: deque[float] = deque(maxlen=lag + 1)
        self._senkou_b_hist: deque[float] = deque(maxlen=lag + 1)
        self._upper_cloud_hist: deque[float] = deque(maxlen=cloud_hist_len)
        self._bottom_cloud_hist: deque[float] = deque(maxlen=cloud_hist_len)
        self._close_hist: deque[float] = deque(maxlen=cloud_hist_len)
        self._high_hist: deque[float] = deque(maxlen=cloud_hist_len)
        self._low_hist: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._atr = AverageTrueRange(int(config.atr_period))
        self._prev_tenkan: float | None = None
        self._prev_kijun: float | None = None
        self._prev_lead_a: float | None = None
        self._prev_lead_b: float | None = None
        self._trail_price = 0.0
        self._entry_price = 0.0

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        snap = self._advance(bar)
        if self._exit_pending:
            self._run_exit_latch()
            return
        if snap is None or self._has_pending():
            return

        close = bar.close.as_double()
        open_ = bar.open.as_double()
        low = bar.low.as_double()
        trend_sig, pamp_sig, upper, bottom, lead_a, lead_b = snap
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long:
            atr_val = self._atr.value * float(self.config.atr_multiplier)
            swing_low = min(self._low_hist) if self._low_hist else low
            next_trail = swing_low - atr_val
            if self._trail_price <= 0.0 or next_trail > self._trail_price:
                self._trail_price = next_trail
            tp_hit = False
            if self.config.use_take_profit and self._entry_price > 0.0:
                tp = self._entry_price * (1.0 + float(self.config.take_profit_pct) / 100.0)
                tp_hit = close >= tp
            if close <= self._trail_price or tp_hit:
                self._trail_price = self._entry_price = 0.0
                self._run_exit_latch()
                return

        if not is_long and (trend_sig or pamp_sig):
            if self._enter(OrderSide.BUY, close):
                self._trail_price = 0.0
                self._entry_price = close

    def _advance(self, bar: Bar) -> tuple | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        prev_t = self._prev_tenkan
        prev_k = self._prev_kijun
        prev_la = self._prev_lead_a
        prev_lb = self._prev_lead_b
        self._tenkan.update(high, low)
        self._kijun.update(high, low)
        self._senkou_b.update(high, low)
        self._atr.update_raw(high, low, close)
        self._close_hist.append(close)
        self._high_hist.append(high)
        self._low_hist.append(low)
        if (
            prev_t is None
            or prev_k is None
            or not self._tenkan.initialized
            or not self._kijun.initialized
            or not self._senkou_b.initialized
            or not self._atr.initialized
            or len(self._close_hist) < int(self.config.cloud_displacement) + 1
        ):
            self._snapshot_lines()
            return None

        tenkan = self._tenkan.value
        kijun = self._kijun.value
        senkou_b = self._senkou_b.value
        assert tenkan is not None and kijun is not None and senkou_b is not None
        lead_a = (tenkan + kijun) / 2.0
        self._senkou_a_hist.append(lead_a)
        self._senkou_b_hist.append(senkou_b)
        if len(self._senkou_a_hist) < self._senkou_a_hist.maxlen:
            self._snapshot_lines(tenkan, kijun, lead_a, senkou_b)
            return None

        disp = int(self.config.cloud_displacement)
        upper = self._senkou_a_hist[-disp]
        bottom = self._senkou_b_hist[-disp]
        self._upper_cloud_hist.append(upper)
        self._bottom_cloud_hist.append(bottom)
        close_disp = self._close_hist[-1 - disp] if len(self._close_hist) > disp else close
        tk_cross = _crossed_over(prev_t, prev_k, tenkan, kijun)
        nsignal5 = close > close_disp
        nsignal6 = close > bottom and close > upper and close > open_
        nsignal8 = (
            tk_cross
            and tenkan > bottom
            and tenkan > upper
            and kijun > bottom
            and kijun > upper
        )
        trend_sig = nsignal5 and nsignal6 and nsignal8

        signal6 = close > bottom and close > upper and close > open_
        signal7 = lead_a > senkou_b
        signal8 = tenkan > kijun
        cloud_ready = len(self._upper_cloud_hist) > disp and len(self._high_hist) > disp
        if cloud_ready:
            upper_at_disp = self._upper_cloud_hist[-1 - disp]
            bottom_at_disp = self._bottom_cloud_hist[-1 - disp]
            high_at_disp = self._high_hist[-1 - disp]
            signal5 = (
                close > bottom_at_disp
                and close > upper_at_disp
                and close > high_at_disp
            )
        else:
            signal5 = False
        burst_ready = (
            cloud_ready
            and len(self._upper_cloud_hist) > disp + 1
            and len(self._close_hist) >= 2
            and len(self._high_hist) > disp + 1
        )
        if burst_ready:
            close_prev = self._close_hist[-2]
            upper_at_disp1 = self._upper_cloud_hist[-1 - (disp + 1)]
            bottom_at_disp1 = self._bottom_cloud_hist[-1 - (disp + 1)]
            high_at_disp1 = self._high_hist[-1 - (disp + 1)]
            signal5b = (
                close_prev <= bottom_at_disp1
                or close_prev <= upper_at_disp1
                or close <= high_at_disp1
            )
        else:
            signal5b = False
        if len(self._upper_cloud_hist) >= 2 and len(self._close_hist) >= 2:
            close_prev = self._close_hist[-2]
            upper_prev = self._upper_cloud_hist[-2]
            bottom_prev = self._bottom_cloud_hist[-2]
            signal6b = close_prev <= bottom_prev or close_prev <= upper_prev
        else:
            signal6b = False
        signal7b = prev_la is not None and prev_lb is not None and prev_la <= prev_lb
        pamp_sig = (
            signal5
            and signal6
            and signal7
            and signal8
            and (signal5b or signal6b or signal7b)
        )

        self._snapshot_lines(tenkan, kijun, lead_a, senkou_b)
        return trend_sig, pamp_sig, upper, bottom, lead_a, senkou_b

    def _snapshot_lines(
        self,
        tenkan: float | None = None,
        kijun: float | None = None,
        lead_a: float | None = None,
        lead_b: float | None = None,
    ) -> None:
        if tenkan is not None:
            self._prev_tenkan = tenkan
        if kijun is not None:
            self._prev_kijun = kijun
        if lead_a is not None:
            self._prev_lead_a = lead_a
        if lead_b is not None:
            self._prev_lead_b = lead_b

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
        self._senkou_a_hist.clear()
        self._senkou_b_hist.clear()
        self._upper_cloud_hist.clear()
        self._bottom_cloud_hist.clear()
        self._close_hist.clear()
        self._high_hist.clear()
        self._low_hist.clear()
        self._prev_tenkan = self._prev_kijun = None
        self._prev_lead_a = self._prev_lead_b = None
        self._trail_price = self._entry_price = 0.0
        self._exit_pending = False
