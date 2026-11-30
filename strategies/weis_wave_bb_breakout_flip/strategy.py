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
from nautilus_trader.indicators import AverageTrueRange, BollingerBands
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "weis-wave-bb-breakout-flip"


class WeisWaveBbBreakoutFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    renko_atr_length: PositiveInt = 14
    bb_length: PositiveInt = 14
    bb_std: PositiveFloat = 2.0
    price_source: str = "close"
    use_true_range_volume: bool = False
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class WeisWaveBbBreakoutFlip(Strategy):
    """Weis wave direction with Bollinger band breakout entries.

    FMZ index 5668 (韦氏布林带交易策略Weis-Wave-Bollinger-Band-Trading-Strategy.md).
    Long when close breaks above the upper band and Weis wave direction is up;
    short when close breaks below the lower band and direction is down. Exit when
    wave direction reverses (Pine ``strategy.exit`` ``when=`` semantics; tick
    profit/loss omitted as asset-specific literals). Pine default price source
    ``Close`` and ``useTrueRange=Auto`` (bar volume when present).
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot. A reversal closes the open position
    reduce-only first and opens only in ``on_position_closed`` once flat with no pending
    orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price (``avg_px_open``), then latches (cancel open orders, keep closing) until
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: WeisWaveBbBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.price_source not in {"close", "open_close", "high_low"}:
            raise ValueError(f"Unsupported price_source: {config.price_source}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.renko_atr_length))
        self._bb = BollingerBands(int(config.bb_length), float(config.bb_std))
        self._prev_close: float | None = None
        self._renko_close = 0.0
        self._direction = 0
        self._wave_volume = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        state = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = (
            in_position
            and not self._exit_pending
            and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return

        close = state["close"]
        direction_up = state["direction_up"]
        direction_down = state["direction_down"]
        wave_exit = (is_long and direction_down) or (is_short and direction_up)
        if wave_exit:
            is_long = is_short = False

        entry: tuple[OrderSide, float] | None = None
        if state["momentum_bull"] and direction_up and self.config.allow_long and not is_long:
            entry = (OrderSide.BUY, close)
        elif state["momentum_bear"] and direction_down and self.config.allow_short and not is_short:
            entry = (OrderSide.SELL, close)

        if in_position and (wave_exit or entry is not None):
            # Close first; a same-bar opposite entry opens only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry is not None:
            self._enter(*entry)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, compared scaled by 100."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_price = bar.open.as_double()
        prev_close = self._prev_close
        self._atr.update_raw(high, low, close)
        self._bb.update_raw(close, close, close)
        if not self._atr.initialized or not self._bb.initialized:
            self._prev_close = close
            return None

        brick = float(self._atr.value)
        if self.config.price_source == "high_low":
            hi = high
            lo = low
        elif self.config.price_source == "open_close":
            hi = max(close, open_price)
            lo = min(close, open_price)
        else:
            hi = close
            lo = close
        prev_renko = self._renko_close
        if prev_close is None:
            self._renko_close = close
            self._prev_close = close
            return None

        prev_high = prev_renko + brick
        prev_low = prev_renko - brick
        if hi > prev_high:
            curr_renko = hi
        elif lo < prev_low:
            curr_renko = lo
        else:
            curr_renko = prev_renko

        prev_direction = self._direction
        if curr_renko > prev_renko:
            direction = 1
        elif curr_renko < prev_renko:
            direction = -1
        else:
            direction = prev_direction

        tr_vol = max(high - low, abs(high - prev_close), abs(low - prev_close))
        vol = tr_vol if self.config.use_true_range_volume else float(bar.volume)
        if direction == prev_direction and prev_direction != 0:
            wave_volume = self._wave_volume + vol
        else:
            wave_volume = vol

        self._renko_close = curr_renko
        self._direction = direction
        self._wave_volume = wave_volume
        self._prev_close = close

        upper = float(self._bb.upper)
        lower = float(self._bb.lower)
        if not trade:
            return None
        return {
            "close": close,
            "direction_up": direction > 0,
            "direction_down": direction < 0,
            "momentum_bull": close > upper,
            "momentum_bear": close < lower,
        }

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._atr.reset()
        self._bb.reset()
        self._prev_close = None
        self._renko_close = 0.0
        self._direction = 0
        self._wave_volume = 0.0
