from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-sma-rsi-atr-bracket-flip"


@dataclass
class _TfState:
    short_ma: SimpleMovingAverage
    long_ma: SimpleMovingAverage
    rsi: RelativeStrengthIndex
    short_val: float = 0.0
    long_val: float = 0.0
    rsi_val: float = 0.0


class MtfSmaRsiAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    short_ma_length: PositiveInt = 9
    long_ma_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    atr_length: PositiveInt = 14
    stop_loss_atr_mult: PositiveFloat = 1.5
    take_profit_atr_mult: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfSmaRsiAtrBracketFlip(Strategy):
    """1h + 15m SMA/RSI confirmation with ATR bracket long-short flip.

    FMZ index 3801 (Multi-Timeframe-Moving-Average-and-RSI-Trend-Trading-Strategy.md).
    ``request.security(..., "60", ...)`` feeds the higher-timeframe filter; chart bars are
    15-minute SMA/RSI confirmation. Long when both TFs have short MA above long MA and RSI is
    not overbought; short is symmetric with oversold guard. ATR stop/limit brackets refreshed
    from the current bar close while the matching condition stays true. Chart TF: 15m (Pine has
    no backtest period header); HTF ``1-HOUR`` catalog required. Pine ``position_size = capital
    * risk% / atr`` replaced with ``notional_fraction``.
    Review 2026-08-17: refresh brackets from close (not entry) while signal condition holds.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The ATR
    brackets re-anchor to the close while the signal holds, so they are not a fixed loss
    exit: ``stop_loss_pct`` also closes when a completed bar breaches that distance from
    the actual average entry (also after a restart); a net position without a strategy
    position record is closed. Bracket and stop exits latch until flat with nothing pending.
    """

    def __init__(self, config: MtfSmaRsiAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.short_ma_length >= config.long_ma_length:
            raise ValueError("short_ma_length must be less than long_ma_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = BarType.from_str(f"{config.instrument_id}-{config.htf_bar_spec}")
        self._ltf = _TfState(
            short_ma=SimpleMovingAverage(int(config.short_ma_length)),
            long_ma=SimpleMovingAverage(int(config.long_ma_length)),
            rsi=RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER),
        )
        self._htf = _TfState(
            short_ma=SimpleMovingAverage(int(config.short_ma_length)),
            long_ma=SimpleMovingAverage(int(config.long_ma_length)),
            rsi=RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER),
        )
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side: OrderSide | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_tf(self._htf, data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance_ltf(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_tf(self._htf, bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and (
            self._risk_exit_hit(high, low, is_long=is_long)
            or self._bracket_hit(high=high, low=low, is_long=is_long)
        )

        long_sig, short_sig = self._advance_ltf(bar, trade=True)
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        close = bar.close.as_double()
        if long_sig:
            if is_short:
                self._clear_brackets()
                self._flip(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif short_sig:
            if is_long:
                self._clear_brackets()
                self._flip(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _open(self, side: OrderSide, close: float) -> None:
        """Enter when not already on this side; (re)arm brackets from the close while on it."""
        trade_id = self.config.instrument_id
        on_side = self.portfolio.is_net_long if side == OrderSide.BUY else self.portfolio.is_net_short
        if not on_side(trade_id):
            self._enter(side, close)
        if on_side(trade_id):
            self._arm_brackets(side, close)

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
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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

    def _advance_tf(self, state: _TfState, close: float) -> None:
        state.short_ma.update_raw(close)
        state.long_ma.update_raw(close)
        state.rsi.update_raw(close)
        if state.short_ma.initialized:
            state.short_val = float(state.short_ma.value)
        if state.long_ma.initialized:
            state.long_val = float(state.long_ma.value)
        if state.rsi.initialized:
            state.rsi_val = float(state.rsi.value) * 100.0

    def _advance_ltf(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._advance_tf(self._ltf, close)
        self._atr.handle_bar(bar)
        if not trade:
            return False, False
        if not self._ready():
            return False, False

        long_htf = (
            self._htf.short_val > self._htf.long_val
            and self._htf.rsi_val < float(self.config.rsi_overbought)
        )
        short_htf = (
            self._htf.short_val < self._htf.long_val
            and self._htf.rsi_val > float(self.config.rsi_oversold)
        )
        long_ltf = (
            self._ltf.short_val > self._ltf.long_val
            and self._ltf.rsi_val < float(self.config.rsi_overbought)
        )
        short_ltf = (
            self._ltf.short_val < self._ltf.long_val
            and self._ltf.rsi_val > float(self.config.rsi_oversold)
        )
        return long_htf and long_ltf, short_htf and short_ltf

    def _ready(self) -> bool:
        return (
            self._ltf.short_ma.initialized
            and self._ltf.long_ma.initialized
            and self._ltf.rsi.initialized
            and self._htf.short_ma.initialized
            and self._htf.long_ma.initialized
            and self._htf.rsi.initialized
            and self._atr.initialized
        )

    def _arm_brackets(self, side: OrderSide, close: float) -> None:
        atr = float(self._atr.value)
        if side == OrderSide.BUY:
            self._stop_price = close - float(self.config.stop_loss_atr_mult) * atr
            self._take_profit_price = close + float(self.config.take_profit_atr_mult) * atr
        else:
            self._stop_price = close + float(self.config.stop_loss_atr_mult) * atr
            self._take_profit_price = close - float(self.config.take_profit_atr_mult) * atr
        self._bracket_side = side

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side = None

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._ltf.short_ma.reset()
        self._ltf.long_ma.reset()
        self._ltf.rsi.reset()
        self._htf.short_ma.reset()
        self._htf.long_ma.reset()
        self._htf.rsi.reset()
        self._atr.reset()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
