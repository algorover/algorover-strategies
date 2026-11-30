from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Rma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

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


STRATEGY_SLUG = "noro-fast-rsi-minmax-flip"


class NoroFastRsiMinmaxFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_fast_rsi: bool = True
    use_minmax: bool = True
    use_sma_filter: bool = False
    sma_filter_period: PositiveInt = 20
    fast_rsi_period: PositiveInt = 7
    rsi_limit: PositiveFloat = 30.0
    rsi_bars: PositiveInt = 1
    minmax_bars: PositiveInt = 1
    body_sma_period: PositiveInt = 10
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class NoroFastRsiMinmaxFlip(Strategy):
    """Noro fast RSI and min/max body-filter long-short flip.

    FMZ index 5610 (针对加密货币的快速RSI跳空策略Fast-RSI-Gap-Trading-Strategy-for-
    Cryptocurrencies.md). Executable Pine combines fast Wilder RSI thresholds,
    consecutive min/max expansion signals, optional SMA filter, and body-size filters;
    exits on RSI reversion with a larger body filter. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Narrative gap language is not present in Pine code.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate, percent stop
    from the actual average entry with an exit latch, reduce-only reversals.
    """

    def __init__(self, config: NoroFastRsiMinmaxFlipConfig) -> None:
        super().__init__(config)
        if config.rsi_limit >= 50.0:
            raise ValueError("rsi_limit must be below 50")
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
        rsi_period = int(config.fast_rsi_period)
        self._up_rma = _Rma(rsi_period)
        self._down_rma = _Rma(rsi_period)
        self._body_sma = SimpleMovingAverage(int(config.body_sma_period))
        self._sma_filter = SimpleMovingAverage(int(config.sma_filter_period))
        self._ups: deque[int] = deque(maxlen=int(config.rsi_bars))
        self._dns: deque[int] = deque(maxlen=int(config.rsi_bars))
        self._mins: deque[int] = deque(maxlen=int(config.minmax_bars))
        self._maxs: deque[int] = deque(maxlen=int(config.minmax_bars))
        self._prev_close: float | None = None
        self._prev_min_body: float | None = None
        self._prev_max_body: float | None = None
        self._prev_bar_dir = 0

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
        signals = self._advance(bar, trade=True)
        if self._risk_exit(bar):
            return
        if signals is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if signals["exit"]:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self._has_pending():
            return

        close = bar.close.as_double()
        # Close any opposite position reduce-only first; the new side opens only once flat.
        if signals["long"] and self.config.allow_long and not is_long:
            self._reverse_to(OrderSide.BUY, close)
        elif signals["short"] and self.config.allow_short and not is_short:
            self._reverse_to(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        body = abs(close - open_)
        self._body_sma.update_raw(body)
        self._sma_filter.update_raw(close)

        fast_rsi = self._fast_rsi(close)
        if fast_rsi is None or not self._body_sma.initialized:
            return None
        if self.config.use_sma_filter and not self._sma_filter.initialized:
            return None

        bar_dir = 1 if close > open_ else -1 if close < open_ else 0
        abody = float(self._body_sma.value)
        uplimit = 100.0 - float(self.config.rsi_limit)
        dnlimit = float(self.config.rsi_limit)
        self._ups.append(1 if fast_rsi > uplimit else 0)
        self._dns.append(1 if fast_rsi < dnlimit else 0)
        uprsi = len(self._ups) == int(self.config.rsi_bars) and all(self._ups)
        dnrsi = len(self._dns) == int(self.config.rsi_bars) and all(self._dns)

        min_body = min(close, open_)
        max_body = max(close, open_)
        min_signal = 0
        max_signal = 0
        if self._prev_min_body is not None and self._prev_max_body is not None:
            min_signal = (
                1
                if min_body < self._prev_min_body and bar_dir == -1 and self._prev_bar_dir == -1
                else 0
            )
            max_signal = (
                1
                if max_body > self._prev_max_body and bar_dir == 1 and self._prev_bar_dir == 1
                else 0
            )
        self._mins.append(min_signal)
        self._maxs.append(max_signal)
        mins = len(self._mins) == int(self.config.minmax_bars) and all(self._mins)
        maxs = len(self._maxs) == int(self.config.minmax_bars) and all(self._maxs)

        sma_val = float(self._sma_filter.value) if self._sma_filter.initialized else close

        long_sig = short_sig = exit_sig = False
        if trade:
            avg_entry = self._avg_entry_price()
            up1 = (
                self.config.use_fast_rsi
                and bar_dir == -1
                and (avg_entry is None or close < avg_entry)
                and dnrsi
                and body > abody / 5.0
            )
            dn1 = (
                self.config.use_fast_rsi
                and bar_dir == 1
                and (avg_entry is None or close > avg_entry)
                and uprsi
                and body > abody / 5.0
            )
            up2 = (
                self.config.use_minmax
                and mins
                and (close > sma_val or not self.config.use_sma_filter)
                and fast_rsi < 70.0
            )
            dn2 = (
                self.config.use_minmax
                and maxs
                and (close < sma_val or not self.config.use_sma_filter)
                and fast_rsi > 30.0
            )
            long_sig = up1 or up2
            short_sig = dn1 or dn2
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
            exit_sig = (
                (is_long and fast_rsi > dnlimit and bar_dir == 1)
                or (is_short and fast_rsi < uplimit and bar_dir == -1)
            ) and body > abody / 2.0

        self._prev_bar_dir = bar_dir
        self._prev_min_body = min_body
        self._prev_max_body = max_body
        if not trade:
            return {"long": False, "short": False, "exit": False}
        return {"long": long_sig, "short": short_sig, "exit": exit_sig}

    def _fast_rsi(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        up = self._up_rma.update(max(change, 0.0))
        down = self._down_rma.update(max(-change, 0.0))
        if up is None or down is None:
            return None
        if down == 0.0:
            return 100.0 if up > 0.0 else 0.0
        if up == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + up / down)

    def _avg_entry_price(self) -> float | None:
        if self.cache is None:
            return None
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._up_rma.reset()
        self._down_rma.reset()
        self._body_sma.reset()
        self._sma_filter.reset()
        self._ups.clear()
        self._dns.clear()
        self._mins.clear()
        self._maxs.clear()
        self._prev_close = None
        self._prev_min_body = None
        self._prev_max_body = None
        self._prev_bar_dir = 0
