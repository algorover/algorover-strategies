from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-rsi-bb-revert-exit"


class StochRsiBbRevertExitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    stoch_smooth_k: PositiveInt = 3
    stoch_smooth_d: PositiveInt = 3
    bb_length: PositiveInt = 20
    bb_std_dev: PositiveFloat = 2.0
    stoch_entry_oversold: PositiveFloat = 0.1
    stoch_entry_overbought: PositiveFloat = 0.9
    stoch_exit_long: PositiveFloat = 0.2
    stoch_exit_short: PositiveFloat = 0.8
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class StochRsiBbRevertExit(Strategy):
    """Stochastic RSI plus Bollinger Band mean-reversion entries with RSI exits.

    FMZ index 3828 (Multi-Factor-Mean-Reversion-Strategy-A-Mean-Reversion-Trading-
    System-Combining-Stochastic-RSI-and-Bollinger-Bands.md). Long when
    ``stochRSI < 0.1 and close <= lower``; short when ``stochRSI > 0.9 and close >= upper``.
    Exit long when ``stochRSI > 0.2``; exit short when ``stochRSI < 0.8``. Pine
    ``request.security(..., "5", ...)`` → ``5-MINUTE-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar low (long) / high (short) breaches the percentage from the actual
    average entry (``avg_px_open``), then latches (cancel open orders, keep closing)
    until flat with nothing pending; a position without a strategy record is closed the
    same way. After a signal exit a new entry is sized only when actually flat.
    Known port issue kept unchanged (owner decision): the StochRSI value is on a 0-100
    scale while the preset entry/exit thresholds (0.1/0.9/0.2/0.8) are on a 0-1 scale.
    """

    def __init__(self, config: StochRsiBbRevertExitConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self._rsi_hist: deque[float] = deque(maxlen=int(config.rsi_length) + int(config.stoch_smooth_k))
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stoch_smooth_k))
        self._k_line: deque[float] = deque(maxlen=int(config.stoch_smooth_d))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))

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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        if is_long and state["exit_long"]:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if is_short and state["exit_short"]:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False
        # Size a new entry only once actually flat with nothing pending.
        if self._has_pending() or not self._is_flat():
            return
        if state["buy_signal"] and not is_long and not is_short:
            self._enter(OrderSide.BUY, close)
        elif state["sell_signal"] and not is_short and not is_long:
            self._enter(OrderSide.SELL, close)

    def _stoch_rsi(self) -> float | None:
        stoch_len = int(self.config.rsi_length)
        if len(self._rsi_hist) < stoch_len:
            return None
        window = list(self._rsi_hist)[-stoch_len:]
        lo, hi = min(window), max(window)
        if hi <= lo:
            raw = 0.0
        else:
            raw = 100.0 * (window[-1] - lo) / (hi - lo)
        self._raw_stoch.append(raw)
        if not self._raw_stoch:
            return None
        k = sum(self._raw_stoch) / len(self._raw_stoch)
        self._k_line.append(k)
        if not self._k_line:
            return None
        d = sum(self._k_line) / len(self._k_line)
        return (k + d) / 2.0

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_std_dev) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None
        self._rsi_hist.append(self._rsi.value)
        stoch_rsi = self._stoch_rsi()
        bands = self._bands()
        if stoch_rsi is None or bands is None:
            return None
        _, upper, lower = bands
        buy_signal = (
            stoch_rsi < float(self.config.stoch_entry_oversold) and close <= lower
        )
        sell_signal = (
            stoch_rsi > float(self.config.stoch_entry_overbought) and close >= upper
        )
        exit_long = stoch_rsi > float(self.config.stoch_exit_long)
        exit_short = stoch_rsi < float(self.config.stoch_exit_short)
        if not trade:
            return None
        return {
            "buy_signal": buy_signal,
            "sell_signal": sell_signal,
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._rsi_hist.clear()
        self._raw_stoch.clear()
        self._k_line.clear()
        self._closes.clear()
        self._exit_pending = False
