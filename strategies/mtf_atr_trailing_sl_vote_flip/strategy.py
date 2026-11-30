from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-atr-trailing-sl-vote-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _TrailingSlFeed:
    def __init__(self, atr_period: int, atr_mult: float) -> None:
        self._atr = AverageTrueRange(atr_period, ma_type=MovingAverageType.WILDER)
        self._atr_mult = atr_mult
        self._pos = 0
        self._trailing_sl = 0.0
        self._vote = 0

    @property
    def vote(self) -> int:
        return self._vote

    @property
    def initialized(self) -> bool:
        return self._atr.initialized

    def update(self, bar: Bar) -> None:
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        self._atr.update_raw(h, l, c)
        if not self._atr.initialized:
            return
        sl_val = self._atr_mult * float(self._atr.value)
        prev_pos = self._pos
        prev_sl = self._trailing_sl
        long_signal = prev_pos != 1 and h > prev_sl
        short_signal = prev_pos != -1 and l < prev_sl
        if short_signal:
            self._trailing_sl = h + sl_val
        elif long_signal:
            self._trailing_sl = l - sl_val
        elif prev_pos == 1:
            self._trailing_sl = max(l - sl_val, prev_sl)
        elif prev_pos == -1:
            self._trailing_sl = min(h + sl_val, prev_sl)
        self._pos = 1 if long_signal else -1 if short_signal else prev_pos
        if l <= self._trailing_sl:
            self._vote = -1
        elif h >= self._trailing_sl:
            self._vote = 1

    def reset(self) -> None:
        self._atr.reset()
        self._pos = 0
        self._trailing_sl = 0.0
        self._vote = 0


class MtfAtrTrailingSlVoteFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf1_bar_spec: str = "2-HOUR-LAST-EXTERNAL"
    htf2_bar_spec: str = "6-HOUR-LAST-EXTERNAL"
    htf3_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class MtfAtrTrailingSlVoteFlip(Strategy):
    """Four-feed ATR trailing-stop vote flip strategy.

    FMZ index 4098 (Multi-Timeframe-Trailing-Stop-Loss-Strategy.md).
    Each feed runs Pine ``tsl()`` then vote from price vs trailing SL; enter long when
    total_pos==4, short when==-4; close long when total<=0, short when>=0.
    Source TF2/TF3/TF4 120/180/240 minutes → ``2-HOUR`` + ``6-HOUR`` (180m/3h unsupported;
    nearest longer Binance bar) + ``4-HOUR``; chart ``1h`` → ``1-HOUR``.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). A consensus exit or reversal closes
    reduce-only first; a same-bar entry opens only in ``on_position_closed`` once flat
    with nothing pending. The vote exit is not a price stop, so the added
    ``stop_loss_pct`` closes when a completed bar breaches that distance from the actual
    average entry (so it also covers a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MtfAtrTrailingSlVoteFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._feeds: dict[BarType, _TrailingSlFeed] = {}
        specs = (
            config.bar_type,
            _derive_bar_type(config.instrument_id, config.htf1_bar_spec),
            _derive_bar_type(config.instrument_id, config.htf2_bar_spec),
            _derive_bar_type(config.instrument_id, config.htf3_bar_spec),
        )
        for bar_type in specs:
            self._feeds[bar_type] = _TrailingSlFeed(
                int(config.atr_period),
                float(config.atr_multiplier),
            )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in self._feeds:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type in self._feeds:
            self._feeds[data.bar_type].update(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type not in self._feeds:
            return
        self._feeds[bar.bar_type].update(bar)
        if bar.bar_type != self.signal_bar_type:
            return
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not all(feed.initialized for feed in self._feeds.values()):
            return
        if self._has_pending():
            return

        total = self._total_vote()
        close = bar.close.as_double()
        if (is_long and total <= 0) or (is_short and total >= 0):
            # Consensus broke: close first; a same-bar entry opens only once flat.
            side = OrderSide.BUY if total == 4 else OrderSide.SELL if total == -4 else None
            if side is None:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            else:
                self._flip(side, close)
            return

        if total == 4 and not is_long:
            self._enter(OrderSide.BUY, close)
        elif total == -4 and not is_short:
            self._enter(OrderSide.SELL, close)

    def _total_vote(self) -> int:
        return sum(feed.vote for feed in self._feeds.values())

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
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
        for bar_type in self._feeds:
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        for feed in self._feeds.values():
            feed.reset()
        self._exit_pending = False
        self._deferred_entry = None
