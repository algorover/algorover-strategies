from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ohlc4-sma-envelope-pyramid-flip"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class Ohlc4SmaEnvelopePyramidFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 3
    long_shifts_pct: tuple[float, ...] = (-4.0, -7.0, -10.0)
    short_shifts_pct: tuple[float, ...] = (4.0, 7.0, 10.0)
    use_longs: bool = True
    use_shorts: bool = True
    stop_loss_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 15
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ohlc4SmaEnvelopePyramidFlip(Strategy):
    """OHLC4 SMA envelope pyramid limit grid with MA flatten.

    FMZ index 5003 (移动平均envelop通道趋势跟踪策略Moving-Average-Envelop-Channel-Trend-Following-Strategy.md).
    Executable Pine defaults: SMA(3) on OHLC4, long limit grid at -4/-7/-10% shifts,
    short grid at +4/+7/+10%, ``strategy.exit`` limit at the envelope MA, and
    ``strategy.close`` when price crosses back through the MA. Limit fills are
    approximated with bar low/high touches (market). Custom close MA modes,
    PCMA/DEMA/ZLEMA, and date gates omitted as unused in defaults.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3. ``order_fraction`` is the ladder
    budget of one side (it replaces the account-balance ``notional_fraction``);
    each touched level is one leg of ``order_fraction / levels`` sized by the
    shared managed decision with the Runtime exposure snapshot, and legs
    submitted on the same bar add their notional to the reserved exposure. Each
    level fills at most once per position, so one side holds at most its level
    count. Added ``stop_loss_pct`` loss exit from the actual average fill on
    completed bars; it, or a position without recorded legs or average entry
    (e.g. after a restart), cancels open orders and latches reduce-only closes
    until flat.
    """

    def __init__(self, config: Ohlc4SmaEnvelopePyramidFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        long_levels = [s for s in config.long_shifts_pct if s != 0.0]
        short_levels = [s for s in config.short_shifts_pct if s != 0.0]
        if not long_levels and not short_levels:
            raise ValueError("at least one envelope shift must be non-zero")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma = SimpleMovingAverage(int(config.ma_length))
        self._long_levels = long_levels
        self._short_levels = short_levels
        self._long_filled = 0
        self._short_filled = 0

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
        ma = self._advance(bar, trade=True)
        if ma is None:
            return

        low = bar.low.as_double()
        high = bar.high.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or self._risk_exit_required(bar, is_long, is_short):
            self._long_filled = 0
            self._short_filled = 0
            self._latch_exit()
            return

        if is_long and (high >= ma or close > ma):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._long_filled = 0
            is_long = False
        if is_short and (low <= ma or close < ma):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._short_filled = 0
            is_short = False

        if self._has_pending():
            return

        if not is_long:
            self._long_filled = 0
        if not is_short:
            self._short_filled = 0
        long_count = len(self._long_levels)
        short_count = len(self._short_levels)
        prior_legs: list[tuple[str, float]] = []
        if self.config.use_longs and not is_short and long_count:
            leg_multiplier = 1.0 / float(long_count)
            for level_idx, shift in enumerate(self._long_levels, start=1):
                if self._long_filled >= level_idx:
                    continue
                band = ma * (1.0 + shift / 100.0)
                if low <= band:
                    if not self._enter(OrderSide.BUY, close, leg_multiplier, prior_legs):
                        break
                    self._long_filled = level_idx

        if self.config.use_shorts and not is_long and short_count:
            leg_multiplier = 1.0 / float(short_count)
            for level_idx, shift in enumerate(self._short_levels, start=1):
                if self._short_filled >= level_idx:
                    continue
                band = ma * (1.0 + shift / 100.0)
                if high >= band:
                    if not self._enter(OrderSide.SELL, close, leg_multiplier, prior_legs):
                        break
                    self._short_filled = level_idx

    def _advance(self, bar: Bar, *, trade: bool) -> float | None:
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        self._ma.update_raw(ohlc4)
        if not self._ma.initialized:
            return None
        if not trade:
            return None
        return float(self._ma.value)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(
        self,
        side: OrderSide,
        price: float,
        multiplier: float,
        prior_legs: list[tuple[str, float]],
    ) -> bool:
        """Submit one leg and record it so later same-bar legs count it exactly once."""
        quantity = self._qty(price, multiplier, tuple(prior_legs))
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        prior_legs.append(
            (str(order.client_order_id), float(quantity) * price * float(self.instrument.multiplier)),
        )
        return True

    def _risk_exit_required(self, bar: Bar, is_long: bool, is_short: bool) -> bool:
        """Stop from the actual average fill; a position without recorded legs fails closed."""
        if not (is_long or is_short):
            return False
        if (is_long and self._long_filled <= 0) or (is_short and self._short_filled <= 0):
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            1 if is_long else -1,
            avg,
            bar.high.as_double(),
            bar.low.as_double(),
            float(self.config.stop_loss_pct),
        )

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _qty(
        self,
        price: float,
        size_multiplier: float = 1.0,
        prior_legs: tuple[tuple[str, float], ...] = (),
    ):
        """Size one leg from the Runtime snapshot plus this bar's earlier legs.

        Earlier legs are excluded from the snapshot and added back explicitly at their
        submitted notional, so a leg is counted exactly once whether or not the Runtime
        has already reserved it.
        """
        try:
            excluded = {"exclude_order_ids": tuple(key for key, _ in prior_legs)} if prior_legs else {}
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
                **excluded,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure + sum(n for _, n in prior_legs)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                strategy_size_multiplier=size_multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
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
        self._ma.reset()
        self._long_filled = 0
        self._short_filled = 0
        self._exit_pending = False
