from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "tema-supertrend-ha-pct-bracket-flip"


class _PineEma:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._alpha = 2.0 / (length + 1.0)

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = value
            return self.value
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _TemaEngine:
    def __init__(self, length: int) -> None:
        self._e1 = _PineEma(length)
        self._e2 = _PineEma(length)
        self._e3 = _PineEma(length)

    def update(self, value: float) -> float | None:
        ema1 = self._e1.update(value)
        if ema1 is None:
            return None
        ema2 = self._e2.update(ema1)
        if ema2 is None:
            return None
        ema3 = self._e3.update(ema2)
        if ema3 is None:
            return None
        return 3.0 * (ema1 - ema2) + ema3

    def reset(self) -> None:
        self._e1.reset()
        self._e2.reset()
        self._e3.reset()


class _HeikinAshi:
    def __init__(self) -> None:
        self._ha_open: float | None = None
        self._prev_ha_close: float | None = None
        self.ha_close: float | None = None

    def update(self, open_: float, high: float, low: float, close: float) -> float | None:
        ha_close = (open_ + high + low + close) / 4.0
        if self._ha_open is None:
            ha_open = (open_ + close) / 2.0
        else:
            ha_open = (self._ha_open + (self._prev_ha_close or ha_close)) / 2.0
        self._ha_open = ha_open
        self._prev_ha_close = ha_close
        self.ha_close = ha_close
        return ha_close

    def reset(self) -> None:
        self._ha_open = None
        self._prev_ha_close = None
        self.ha_close = None


class TemaSupertrendHaPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tema_short_length: PositiveInt = 8
    tema_long_length: PositiveInt = 17
    tema_long2_length: PositiveInt = 58
    atr_length: PositiveInt = 92
    supertrend_mult: PositiveFloat = 3.0
    sma_period: PositiveInt = 17
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 120
    fill_stop_loss_pct: PositiveFloat = 6.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TemaSupertrendHaPctBracketFlip(Strategy):
    """TEMA stack + custom Supertrend + Heikin-Ashi flip with percent brackets.

    FMZ index 4802 (Bitcoin-Multi-factor-Trading-Strategy.md). Executable Pine
    ``3kilos``: long when short TEMA (high) exceeds two longer TEMAs, custom EMA-ATR
    Supertrend is bullish, short TEMA above its SMA, and HA close rises; short
    symmetric. Brackets at 1% TP / 3% SL. Source ``period: 10m`` unsupported on
    Binance → ``1-HOUR-LAST-EXTERNAL`` with lengths scaled 10m→60m (×6).
    Review 2026-08-20: use ``ta.sma(tema1)`` not EMA; refresh TP/SL from close each
    bar while ``longC``/``shortC`` persists (Pine ``strategy.exit`` each signal bar).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    flip closes the open position reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The source
    brackets are re-anchored to each signal-bar close, so they do not bound loss from
    entry; the added ``fill_stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches that percentage from the actual average
    entry, then latches until flat with nothing pending. After a restart the brackets are
    rebuilt from the actual average entry.
    """

    def __init__(self, config: TemaSupertrendHaPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.fill_stop_loss_pct <= 99.99:
            raise ValueError("fill_stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._tema_short = _TemaEngine(int(config.tema_short_length))
        self._tema_long = _TemaEngine(int(config.tema_long_length))
        self._tema_long2 = _TemaEngine(int(config.tema_long2_length))
        self._atr_ema = _PineEma(int(config.atr_length))
        self._sma = SimpleMovingAverage(int(config.sma_period))
        self._ha = _HeikinAshi()
        self._prev_close: float | None = None
        self._prev_ha_close: float | None = None
        self._up_band: float | None = None
        self._dn_band: float | None = None
        self._uptrend = True
        self._take_profit: float | None = None
        self._stop_loss: float | None = None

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
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                self._clear_brackets()
                return
            is_long = is_short = in_position = False
        if state is None:
            return
        if in_position and (self._take_profit is None or self._stop_loss is None):
            # Restart without local bracket state: rebuild from the actual average entry.
            entry = self._entry_price()
            if entry is not None:
                self._set_brackets(entry, is_long=is_long)

        if is_long and state["long"]:
            self._set_brackets(close, is_long=True)
        elif is_short and state["short"]:
            self._set_brackets(close, is_long=False)

        if is_long and self._take_profit is not None and self._stop_loss is not None:
            if high >= self._take_profit or low <= self._stop_loss:
                self.close_all_positions(iid, reduce_only=True)
                self._clear_brackets()
                return
        if is_short and self._take_profit is not None and self._stop_loss is not None:
            if low <= self._take_profit or high >= self._stop_loss:
                self.close_all_positions(iid, reduce_only=True)
                self._clear_brackets()
                return

        if self._has_pending():
            return

        side = None
        if state["long"] and not is_long:
            side = OrderSide.BUY
        elif state["short"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the old side reduce-only first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            self._clear_brackets()
            return
        self._enter(side, close)

    def _set_brackets(self, entry: float, *, is_long: bool) -> None:
        tp_ratio = float(self.config.take_profit_pct) / 100.0
        sl_ratio = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            self._take_profit = entry * (1.0 + tp_ratio)
            self._stop_loss = entry * (1.0 - sl_ratio)
        else:
            self._take_profit = entry * (1.0 - tp_ratio)
            self._stop_loss = entry * (1.0 + sl_ratio)

    def _clear_brackets(self) -> None:
        self._take_profit = None
        self._stop_loss = None

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hl2 = (high + low) / 2.0

        tema1 = self._tema_short.update(high)
        tema2 = self._tema_long.update(low)
        tema3 = self._tema_long2.update(close)

        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        atr = self._atr_ema.update(tr)

        uptrend = self._uptrend
        if atr is not None:
            up_raw = hl2 - float(self.config.supertrend_mult) * atr
            dn_raw = hl2 + float(self.config.supertrend_mult) * atr
            if self._up_band is None:
                up = up_raw
                dn = dn_raw
            else:
                up = (
                    max(up_raw, self._up_band)
                    if uptrend and self._prev_close is not None
                    else up_raw
                )
                dn = (
                    min(dn_raw, self._dn_band)
                    if not uptrend and self._prev_close is not None
                    else dn_raw
                )
            prev_close = self._prev_close
            if prev_close is not None:
                if prev_close > (self._dn_band if self._dn_band is not None else dn):
                    uptrend = True
                elif prev_close < (self._up_band if self._up_band is not None else up):
                    uptrend = False
            self._up_band = up
            self._dn_band = dn
            self._uptrend = uptrend

        if tema1 is not None:
            self._sma.update_raw(tema1)

        ha_close = self._ha.update(open_, high, low, close)
        prev_ha = self._prev_ha_close

        long_c = short_c = False
        if (
            trade
            and tema1 is not None
            and tema2 is not None
            and tema3 is not None
            and self._sma.initialized
            and ha_close is not None
            and prev_ha is not None
        ):
            sma_val = float(self._sma.value)
            long_c = (
                tema1 > tema2
                and tema1 > tema3
                and uptrend
                and tema1 > sma_val
                and ha_close > prev_ha
            )
            short_c = (
                tema1 < tema2
                and tema1 < tema3
                and not uptrend
                and tema1 < sma_val
                and ha_close < prev_ha
            )

        if ha_close is not None:
            self._prev_ha_close = ha_close
        self._prev_close = close

        if not trade:
            return None
        if tema1 is None or tema2 is None or tema3 is None or not self._sma.initialized:
            return None
        return {"long": long_c, "short": short_c}

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.fill_stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._set_brackets(price, is_long=side == OrderSide.BUY)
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._tema_short.reset()
        self._tema_long.reset()
        self._tema_long2.reset()
        self._atr_ema.reset()
        self._sma.reset()
        self._ha.reset()
        self._prev_close = None
        self._prev_ha_close = None
        self._up_band = None
        self._dn_band = None
        self._uptrend = True
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
