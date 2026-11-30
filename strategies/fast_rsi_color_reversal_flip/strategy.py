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


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, close: float) -> None:
        if self._prev is None:
            self._prev = close
            return
        change = close - self._prev
        self._prev = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self.period:
            self._up += gain
            self._down += loss
            if self._count == self.period:
                self._up /= self.period
                self._down /= self.period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self.period - 1) + gain) / self.period
        self._down = (self._down * (self.period - 1) + loss) / self.period
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            self.value = 100.0 - (100.0 / (1.0 + self._up / self._down))

    def reset(self) -> None:
        self.__init__(self.period)


STRATEGY_SLUG = "fast-rsi-color-reversal-flip"


class FastRsiColorReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_rsi_period: PositiveInt = 28
    rsi_limit: PositiveInt = 30
    rsi_bars: PositiveInt = 4
    color_bars: PositiveInt = 16
    only_profit: bool = True
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FastRsiColorReversalFlip(Strategy):
    """Fast RSI plus consecutive candle-color reversal entries.

    FMZ index 3403 — 基于快速RSI和K线颜色的反转策略Reversal-Strategy-Based-on-Fast-RSI-and-Candlestick-Colors.md.
    Pine ``fastrsi`` uses RMA on gains/losses; long when ``sma(bar,color_bars)==-1``
    and RSI oversold streak, short when ``sma(bar,color_bars)==1`` and overbought.
    Exit one opposite-color bar when trade is profitable (``onlyprofit`` default true).
    Source ``period: 4d`` not on Binance → ``1-DAY-LAST-EXTERNAL``; bar-count
    lengths rescaled ``×4`` (``round(pine * 5760/1440)``) for equivalent lookback.

    Changelog:
    - 2026-08-14: Rescale ``fast_rsi_period`` 7→28, ``color_bars`` 4→16,
      ``rsi_bars`` 1→4 for 4d→1d TF remap.
    - 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
      and exit latch.

    Managed runtime contract: opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot. The entry
    stance filter means an entry only opens from flat (the source never
    reverses on one bar); opening is skipped while any position is open. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when
    a completed bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with
    nothing pending.
    """

    def __init__(self, config: FastRsiColorReversalFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not config.allow_long and not config.allow_short:
            raise ValueError("allow_long and allow_short cannot both be false")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.fast_rsi_period))
        self._bar_dirs: deque[int] = deque(maxlen=max(int(config.color_bars), int(config.rsi_bars)))
        self._overbought_flags: deque[int] = deque(maxlen=int(config.rsi_bars))
        self._oversold_flags: deque[int] = deque(maxlen=int(config.rsi_bars))
        self._exit_pending = False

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
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or signals is None:
            return

        long_sig, short_sig, bar_dir = signals
        close = bar.close.as_double()

        if self._should_exit(is_long=is_long, is_short=is_short, bar_dir=bar_dir, close=close):
            self.close_all_positions(trade_id, reduce_only=True)
            return
        # The stance filter blocks the opposite-side signal while a position is open,
        # so entries only open from flat; never add while any position is open.
        if in_position:
            return
        if long_sig and self.config.allow_long:
            self._enter(OrderSide.BUY, close)
        elif short_sig and self.config.allow_short:
            self._enter(OrderSide.SELL, close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit from the actual average fill; rebuilt from the cache after a restart."""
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

    def _advance(self, bar: Bar, *, trade: bool):
        open_price = bar.open.as_double()
        close = bar.close.as_double()
        if close > open_price:
            bar_dir = 1
        elif close < open_price:
            bar_dir = -1
        else:
            bar_dir = 0
        self._rsi.update(close)
        if not self._rsi.initialized:
            return None
        uplimit = 100.0 - float(self.config.rsi_limit)
        dnlimit = float(self.config.rsi_limit)
        self._overbought_flags.append(1 if self._rsi.value > uplimit else 0)
        self._oversold_flags.append(1 if self._rsi.value < dnlimit else 0)
        self._bar_dirs.append(bar_dir)
        if len(self._bar_dirs) < int(self.config.color_bars):
            return None
        color_window = list(self._bar_dirs)[-int(self.config.color_bars) :]
        avg_color = sum(color_window) / len(color_window)
        uprsi = len(self._overbought_flags) >= int(self.config.rsi_bars) and all(
            self._overbought_flags
        )
        dnrsi = len(self._oversold_flags) >= int(self.config.rsi_bars) and all(self._oversold_flags)
        if not trade:
            return None
        is_long_stance = not self.portfolio.is_net_short(self.config.instrument_id)
        is_short_stance = not self.portfolio.is_net_long(self.config.instrument_id)
        long_sig = avg_color == -1.0 and is_long_stance and dnrsi
        short_sig = avg_color == 1.0 and is_short_stance and uprsi
        return long_sig, short_sig, bar_dir

    def _should_exit(self, *, is_long: bool, is_short: bool, bar_dir: int, close: float) -> bool:
        if not is_long and not is_short:
            return False
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        avg = float(positions[0].avg_px_open)
        profitable = (is_long and close > avg) or (is_short and close < avg)
        if self.config.only_profit and not profitable:
            return False
        return (is_long and bar_dir == 1) or (is_short and bar_dir == -1)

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

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._rsi.reset()
        self._bar_dirs.clear()
        self._overbought_flags.clear()
        self._oversold_flags.clear()
        self._exit_pending = False
