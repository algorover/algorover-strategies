from __future__ import annotations

from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "td-sequential-ma-bracket-flip"


class _BarSince:
    def __init__(self) -> None:
        self._bar = -1
        self._last: int | None = None

    def step(self, condition: bool) -> int:
        self._bar += 1
        if condition:
            self._last = self._bar
            return 0
        if self._last is None:
            return 0
        return self._bar - self._last

    def reset(self) -> None:
        self._bar = -1
        self._last = None


class TdSequentialMaBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    price_flip_long: PositiveInt = 9
    price_flip_short: PositiveInt = 9
    exit_ma_length: PositiveInt = 10
    trend_ma_length: PositiveInt = 200
    profit_target_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 1.0
    allow_long: bool = True
    allow_short: bool = True
    long_trend_above: bool = True
    short_trend_below: bool = True
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TdSequentialMaBracketFlip(Strategy):
    """TD Sequential setup with SMA trend filter, MA exit, and percent brackets.

    FMZ index 5564 (TD-Sequential-Dual-Direction-S-R-Trading-Strategy.md). Default Pine
    uses Both sides, SMA exit MA(10), trend SMA(200) with Above/Below filters, and
    1% profit/stop brackets refreshed each bar. ``barssince(priceflip!=N) > 0`` gate
    follows ``td_sequential_retrace``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The 1% stop and target brackets are measured from the actual average entry
    (``avg_px_open``) on completed bars, so they survive a restart; a hit cancels open
    orders and latches reduce-only closes until flat with nothing pending (no entry on
    that bar). A position without a strategy record is closed. The SMA exit and every
    flip close first; a new side opens only after ``on_position_closed`` proves the
    account flat with nothing pending.
    """

    def __init__(self, config: TdSequentialMaBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.profit_target_pct <= 0.0:
            raise ValueError("profit_target_pct must be positive")
        if not config.allow_long and not config.allow_short:
            raise ValueError("at least one side must be enabled")
        trend_len = int(config.trend_ma_length)
        exit_len = int(config.exit_ma_length)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._closes: deque[float] = deque(maxlen=max(trend_len, exit_len) + 5)
        self._bear_flip = _BarSince()
        self._bull_flip = _BarSince()
        self._pf_not_flip = _BarSince()
        self._pf1_not_flip = _BarSince()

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
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_entry, short_entry, exit_ma = signals
        close = bar.close.as_double()
        allow_long = self.config.allow_long and long_entry
        allow_short = self.config.allow_short and short_entry
        # Source SMA exit; an opposite entry on the same bar is staged behind the close.
        if is_long and close > exit_ma:
            if allow_short:
                self._stage(OrderSide.SELL, close)
            else:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if is_short and close < exit_ma:
            if allow_long:
                self._stage(OrderSide.BUY, close)
            else:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if allow_long and not is_long:
            self._stage(OrderSide.BUY, close)
        elif allow_short and not is_short:
            self._stage(OrderSide.SELL, close)

    def _sma(self, length: int) -> float | None:
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        return sum(window) / length

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        close_4 = self._closes[-4] if len(self._closes) >= 4 else None
        self._closes.append(close)

        exit_ma = self._sma(int(self.config.exit_ma_length))
        trend_ma = self._sma(int(self.config.trend_ma_length))
        if close_4 is None or exit_ma is None or trend_ma is None:
            return None

        bear_flip = close < close_4
        bull_flip = close > close_4
        priceflip = self._bear_flip.step(bear_flip)
        priceflip1 = self._bull_flip.step(bull_flip)
        bars_since_pf = self._pf_not_flip.step(priceflip != int(self.config.price_flip_short))
        bars_since_pf1 = self._pf1_not_flip.step(priceflip1 != int(self.config.price_flip_long))

        buysetup = bear_flip and priceflip1 > 0
        sellsetup = bull_flip and priceflip > 0
        long_entry = buysetup and bars_since_pf1 > 0 and close < exit_ma
        short_entry = sellsetup and bars_since_pf > 0 and close > exit_ma

        if self.config.long_trend_above:
            long_entry = long_entry and close > trend_ma
        else:
            long_entry = long_entry and close < trend_ma

        if self.config.short_trend_below:
            short_entry = short_entry and close < trend_ma
        else:
            short_entry = short_entry and close > trend_ma

        if not trade:
            return None
        return long_entry, short_entry, exit_ma

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source 1% stop/target brackets from the actual average fill (restart-safe)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.profit_target_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - sl) or high * 100.0 >= entry * (100.0 + tp)
        return high * 100.0 >= entry * (100.0 + sl) or low * 100.0 <= entry * (100.0 - tp)

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None


    def _stage(self, side: OrderSide, *args) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, *args)
            return
        self._deferred_entry = (side, *args)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._bear_flip.reset()
        self._bull_flip.reset()
        self._pf_not_flip.reset()
        self._pf1_not_flip.reset()
        self._exit_pending = False
        self._deferred_entry = None
