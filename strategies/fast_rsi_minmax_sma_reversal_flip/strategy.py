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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fast-rsi-minmax-sma-reversal-flip"


class _Rma:
    """Pine ``rma`` / ``ta.rma`` with SMA seed then Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, sample: float) -> float | None:
        if self.value is None:
            self._seed.append(sample)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + sample) / self.period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class FastRsiMinmaxSmaReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 7
    rsi_limit: PositiveInt = 30
    rsi_bars: PositiveInt = 1
    mm_bars: PositiveInt = 1
    sma_period: PositiveInt = 20
    body_ema_period: PositiveInt = 30
    allow_long: bool = True
    allow_short: bool = True
    use_rsi: bool = True
    use_minmax: bool = True
    use_sma: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class FastRsiMinmaxSmaReversalFlip(Strategy):
    """Noro Fast RSI v1.4 plus min/max bars and SMA filter reversal flip.

    FMZ index 4587 (快速RSI反转交易策略Fast-RSI-Reversal-Trading-Strategy.md).
    Executable Pine v3: Fast RSI via ``rma`` of gains/losses (period 7, limit 30);
    long on bear bar + RSI oversold streak + body > EMA(body,30)/5, or consecutive
    lower wicks (min/max) with close above SMA(20); short mirrored. Exit when RSI
    returns through the limit on an aligned bar with body > EMA/2. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Pine ``pyramiding=5`` is NETTING
    here (no same-side adds).

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders.
    The source has no loss exit, so a ``stop_loss_pct`` stop from the actual
    average fill is checked on completed bars; it cancels orders and latches
    reduce-only closes until actually flat. A position found after a restart is
    protected by the same average-fill stop (closed reduce-only without a fill price).
    """

    def __init__(self, config: FastRsiMinmaxSmaReversalFlipConfig) -> None:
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
        if not config.allow_long and not config.allow_short:
            raise ValueError("allow_long and allow_short cannot both be false")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._up_rma = _Rma(int(config.rsi_period))
        self._dn_rma = _Rma(int(config.rsi_period))
        self._prev_close: float | None = None
        self._body_ema = ExponentialMovingAverage(int(config.body_ema_period))
        self._sma = SimpleMovingAverage(int(config.sma_period))
        self._dn_flags: deque[int] = deque(maxlen=int(config.rsi_bars))
        self._up_flags: deque[int] = deque(maxlen=int(config.rsi_bars))
        self._min_flags: deque[int] = deque(maxlen=int(config.mm_bars))
        self._max_flags: deque[int] = deque(maxlen=int(config.mm_bars))
        self._prev_min: float | None = None
        self._prev_max: float | None = None
        self._prev_bar_dir: int | None = None
        self._rsi: float | None = None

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
        flags = self._advance(bar, trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        loss_stop = (is_long or is_short) and self._loss_stop_hit(
            long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
        )
        if self._exit_pending or loss_stop:
            self._run_exit_latch(is_long, is_short)
            return
        if flags is None:
            return
        avg = self._avg_entry()
        flat = not is_long and not is_short
        long_px_ok = flat or (avg is not None and close < avg)
        short_px_ok = flat or (avg is not None and close > avg)
        up1 = (
            flags["bar_dir"] == -1
            and long_px_ok
            and flags["dn_rsi"]
            and flags["body"] > flags["body_ema"] / 5.0
            and self.config.use_rsi
        )
        dn1 = (
            flags["bar_dir"] == 1
            and short_px_ok
            and flags["up_rsi"]
            and flags["body"] > flags["body_ema"] / 5.0
            and self.config.use_rsi
        )
        sma_ok_long = (not self.config.use_sma) or close > flags["sma"]
        sma_ok_short = (not self.config.use_sma) or close < flags["sma"]
        up2 = flags["mins"] and sma_ok_long and self.config.use_minmax
        dn2 = flags["maxs"] and sma_ok_short and self.config.use_minmax
        up = up1 or up2
        dn = dn1 or dn2
        exit_sig = (
            (is_long and flags["rsi"] > flags["dn_limit"] and flags["bar_dir"] == 1)
            or (is_short and flags["rsi"] < flags["up_limit"] and flags["bar_dir"] == -1)
        ) and flags["body"] > flags["body_ema"] / 2.0

        # Pine: entry then close_all. If both fire, net flat.
        if (up or dn) and exit_sig:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if up and self.config.allow_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            elif not is_long:
                self._open(OrderSide.BUY, close)
        elif dn and self.config.allow_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            elif not is_short:
                self._open(OrderSide.SELL, close)
        elif exit_sig and (is_long or is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        if self._prev_close is None:
            self._prev_close = close
            body = abs(close - open_)
            self._body_ema.update_raw(body)
            self._sma.update_raw(close)
            candle_min = min(close, open_)
            candle_max = max(close, open_)
            bar_dir = 1 if close > open_ else (-1 if close < open_ else 0)
            self._prev_min = candle_min
            self._prev_max = candle_max
            self._prev_bar_dir = bar_dir
            return None
        change = close - self._prev_close
        self._prev_close = close
        up_val = self._up_rma.update(max(change, 0.0))
        dn_val = self._dn_rma.update(-min(change, 0.0))
        body = abs(close - open_)
        self._body_ema.update_raw(body)
        self._sma.update_raw(close)
        candle_min = min(close, open_)
        candle_max = max(close, open_)
        bar_dir = 1 if close > open_ else (-1 if close < open_ else 0)
        min_sig = (
            1
            if (
                self._prev_min is not None
                and self._prev_bar_dir is not None
                and candle_min < self._prev_min
                and bar_dir == -1
                and self._prev_bar_dir == -1
            )
            else 0
        )
        max_sig = (
            1
            if (
                self._prev_max is not None
                and self._prev_bar_dir is not None
                and candle_max > self._prev_max
                and bar_dir == 1
                and self._prev_bar_dir == 1
            )
            else 0
        )
        self._min_flags.append(min_sig)
        self._max_flags.append(max_sig)
        self._prev_min = candle_min
        self._prev_max = candle_max
        self._prev_bar_dir = bar_dir
        if up_val is None or dn_val is None or not self._body_ema.initialized or not self._sma.initialized:
            return None
        if dn_val == 0.0:
            rsi = 100.0
        elif up_val == 0.0:
            rsi = 0.0
        else:
            rsi = 100.0 - (100.0 / (1.0 + up_val / dn_val))
        self._rsi = rsi
        up_limit = 100.0 - float(self.config.rsi_limit)
        dn_limit = float(self.config.rsi_limit)
        self._up_flags.append(1 if rsi > up_limit else 0)
        self._dn_flags.append(1 if rsi < dn_limit else 0)
        up_rsi = len(self._up_flags) == int(self.config.rsi_bars) and all(self._up_flags)
        dn_rsi = len(self._dn_flags) == int(self.config.rsi_bars) and all(self._dn_flags)
        mins = len(self._min_flags) == int(self.config.mm_bars) and all(self._min_flags)
        maxs = len(self._max_flags) == int(self.config.mm_bars) and all(self._max_flags)
        if not trade:
            return None
        return {
            "rsi": rsi,
            "up_limit": up_limit,
            "dn_limit": dn_limit,
            "up_rsi": up_rsi,
            "dn_rsi": dn_rsi,
            "mins": mins,
            "maxs": maxs,
            "bar_dir": bar_dir,
            "body": body,
            "body_ema": float(self._body_ema.value),
            "sma": float(self._sma.value),
        }

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    # ------------------------------------------------------------ risk exits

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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._open(*pending)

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
        self._up_rma.reset()
        self._dn_rma.reset()
        self._prev_close = None
        self._body_ema.reset()
        self._sma.reset()
        self._dn_flags.clear()
        self._up_flags.clear()
        self._min_flags.clear()
        self._max_flags.clear()
        self._prev_min = None
        self._prev_max = None
        self._prev_bar_dir = None
        self._rsi = None
        self._pending_reversal = None
        self._exit_pending = False
