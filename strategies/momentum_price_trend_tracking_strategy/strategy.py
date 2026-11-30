from __future__ import annotations

from collections import deque
from collections.abc import Sequence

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


OhlcBar = tuple[float, float, float, float]
STRATEGY_SLUG = "momentum-price-trend-tracking-strategy"


def entry_side_from_components(
    *,
    ma_touches_bar: bool,
    sroc: float,
    open_price: float,
    lower_band: float,
    upper_band: float,
    bp_current: float,
    bp_previous: float,
    bp_two_bars_ago: float,
    sbop_current: float,
    sbop_previous: float,
) -> OrderSide | None:
    """Return the FMZ entry direction from fully warmed indicator values."""
    if (
        ma_touches_bar
        and sroc < 0.0
        and open_price < lower_band
        and bp_previous < bp_current
        and bp_previous < bp_two_bars_ago
        and sbop_previous < sbop_current
    ):
        return OrderSide.BUY
    if (
        ma_touches_bar
        and sroc > 0.0
        and open_price > upper_band
        and bp_previous > bp_current
        and bp_previous > bp_two_bars_ago
        and sbop_previous > sbop_current
    ):
        return OrderSide.SELL
    return None


def _ema(values: Sequence[float], period: int) -> list[float | None]:
    """Return an EMA series seeded with the first complete simple average."""
    result: list[float | None] = [None] * len(values)
    if len(values) < period:
        return result
    current = sum(values[:period]) / period
    result[period - 1] = current
    alpha = 2.0 / (period + 1.0)
    for index in range(period, len(values)):
        current = alpha * values[index] + (1.0 - alpha) * current
        result[index] = current
    return result


def _rma(values: Sequence[float], period: int) -> list[float | None]:
    """Return Pine-compatible running averages for a complete numeric series."""
    result: list[float | None] = [None] * len(values)
    if len(values) < period:
        return result
    current = sum(values[:period]) / period
    result[period - 1] = current
    alpha = 1.0 / period
    for index in range(period, len(values)):
        current = alpha * values[index] + (1.0 - alpha) * current
        result[index] = current
    return result


def calculate_entry_side(
    bars: Sequence[OhlcBar],
    *,
    roc_length: int,
    smoothing_length: int,
    upper_channel_length: int,
    lower_channel_length: int,
    offset_bars: int,
    bears_ema_period: int,
    bop_smoothing: int,
    sma_period: int,
    sma_shift: int,
) -> OrderSide | None:
    """Calculate the completed-bar FMZ signal, returning None during warm-up."""
    required = max(
        smoothing_length + roc_length,
        offset_bars + upper_channel_length,
        offset_bars + lower_channel_length,
        sma_shift + sma_period,
        bears_ema_period + 2,
        bop_smoothing + 1,
    )
    if len(bars) < required:
        return None

    opens = [bar[0] for bar in bars]
    highs = [bar[1] for bar in bars]
    lows = [bar[2] for bar in bars]
    closes = [bar[3] for bar in bars]

    smoothed_prices = _ema(closes, smoothing_length)
    current_ma = smoothed_prices[-1]
    prior_ma = smoothed_prices[-1 - roc_length]
    if current_ma is None or prior_ma is None:
        return None
    if prior_ma == 0.0:
        sroc = 100.0
    elif current_ma == prior_ma:
        sroc = 0.0
    else:
        sroc = 100.0 * (current_ma - prior_ma) / prior_ma

    upper_end = len(bars) - offset_bars
    upper_start = upper_end - upper_channel_length
    lower_start = upper_end - lower_channel_length
    upper_band = max(highs[upper_start:upper_end])
    lower_band = min(lows[lower_start:upper_end])

    sma_end = len(bars) - sma_shift
    sma_start = sma_end - sma_period
    shifted_sma = sum(closes[sma_start:sma_end]) / sma_period

    bears_ema = _ema(closes, bears_ema_period)
    if any(value is None for value in bears_ema[-3:]):
        return None
    bp_current = lows[-1] - float(bears_ema[-1])
    bp_previous = lows[-2] - float(bears_ema[-2])
    bp_two_bars_ago = lows[-3] - float(bears_ema[-3])

    bop_values: list[float] = []
    for open_price, high_price, low_price, close_price in bars:
        price_range = high_price - low_price
        if price_range == 0.0:
            return None
        bop_values.append((close_price - open_price) / price_range)
    smoothed_bop = _rma(bop_values, bop_smoothing)
    if smoothed_bop[-1] is None or smoothed_bop[-2] is None:
        return None

    return entry_side_from_components(
        ma_touches_bar=lows[-1] < shifted_sma < highs[-1],
        sroc=sroc,
        open_price=opens[-1],
        lower_band=lower_band,
        upper_band=upper_band,
        bp_current=bp_current,
        bp_previous=bp_previous,
        bp_two_bars_ago=bp_two_bars_ago,
        sbop_current=float(smoothed_bop[-1]),
        sbop_previous=float(smoothed_bop[-2]),
    )


class MomentumPriceTrendTrackingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_ticks: int = 3000
    stop_loss_ticks: int = 2200
    roc_length: int = 186
    smoothing_length: int = 50
    upper_channel_length: int = 53
    lower_channel_length: int = 53
    offset_bars: int = 91
    bears_ema_period: int = 65
    bop_smoothing: int = 15
    sma_period: int = 74
    sma_shift: int = 37
    warmup_days: int = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0007336


class MomentumPriceTrendTrackingStrategy(Strategy):
    """Track the FMZ momentum, shifted-channel, and shifted-SMA signals.

    The source only enters while flat. Profit and loss inputs are preserved as
    instrument ticks, matching Pine strategy.exit profit and loss semantics.

    Strategy Refactor V3: the legacy fixed ``trade_quantity`` (1 HYPE) is replaced by
    the shared capital-fraction decision with the Runtime exposure snapshot. The tick
    take-profit and stop-loss are anchored on the actual average fill
    (``avg_px_open``); a position without a strategy position record (for example
    after a restart) is closed. Exits cancel open orders and latch reduce-only closes
    until actually flat with nothing pending.
    """

    def __init__(self, config: MomentumPriceTrendTrackingStrategyConfig) -> None:
        super().__init__(config)
        positive_fields = (
            "take_profit_ticks",
            "stop_loss_ticks",
            "roc_length",
            "smoothing_length",
            "upper_channel_length",
            "lower_channel_length",
            "bears_ema_period",
            "bop_smoothing",
            "sma_period",
            "sma_shift",
        )
        for field_name in positive_fields:
            if getattr(config, field_name) < 1:
                raise ValueError(f"{field_name} must be positive")
        if config.offset_bars < 0:
            raise ValueError("offset_bars must be non-negative")
        if config.warmup_days < 1:
            raise ValueError("warmup_days must be at least one")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed max_total_exposure_fraction")

        history_size = max(
            config.smoothing_length + config.roc_length,
            config.offset_bars + config.upper_channel_length,
            config.offset_bars + config.lower_channel_length,
            config.sma_shift + config.sma_period,
            config.bears_ema_period + 2,
            config.bop_smoothing + 1,
        )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars: deque[OhlcBar] = deque(maxlen=history_size)
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        self._bars.append(
            (
                bar.open.as_double(),
                bar.high.as_double(),
                bar.low.as_double(),
                bar.close.as_double(),
            ),
        )

        if self._exit_pending and self._latch_exit():
            return
        if is_long or is_short:
            if self._exit_reached(bar, is_long=is_long):
                self._latch_exit()
            return
        if self._has_pending():
            return

        side = calculate_entry_side(
            list(self._bars),
            roc_length=self.config.roc_length,
            smoothing_length=self.config.smoothing_length,
            upper_channel_length=self.config.upper_channel_length,
            lower_channel_length=self.config.lower_channel_length,
            offset_bars=self.config.offset_bars,
            bears_ema_period=self.config.bears_ema_period,
            bop_smoothing=self.config.bop_smoothing,
            sma_period=self.config.sma_period,
            sma_shift=self.config.sma_shift,
        )
        if side is not None:
            self._submit_entry(side, bar.close.as_double())

    def _exit_reached(self, bar: Bar, *, is_long: bool) -> bool:
        """Tick take-profit/stop-loss from the actual average fill.

        A position without a strategy position record has no recoverable entry and is
        exited rather than held unprotected.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        tick_size = self.instrument.price_increment.as_double()
        take_distance = self.config.take_profit_ticks * tick_size
        stop_distance = self.config.stop_loss_ticks * tick_size
        if is_long:
            return (
                bar.high.as_double() >= entry + take_distance
                or bar.low.as_double() <= entry - stop_distance
            )
        return (
            bar.low.as_double() <= entry - take_distance
            or bar.high.as_double() >= entry + stop_distance
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _submit_entry(self, side: OrderSide, price: float) -> None:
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._exit_pending = False
