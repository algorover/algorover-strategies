from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "logistic-price-forecast"


def _logistic_pred(close: float, std: float, z: float) -> float:
    m = close + std
    a = std / close if close != 0.0 else 0.0
    return m / (1.0 + a * math.exp(-z))


class LogisticPriceForecastConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    net_std_length: PositiveInt = 100
    net_sma_length: PositiveInt = 10
    close_std_length: PositiveInt = 20
    entry_mult: PositiveFloat = 1.005
    exit_mult: PositiveFloat = 0.995
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LogisticPriceForecast(Strategy):
    """Logistic price forecast long with volume-signed z-score input.

    FMZ index 3311. Replicates the Pine volume_pos/volume_neg assignment (current
    bar only, not the loop accumulator). Opens long when ``pred > close * 1.005``;
    closes when ``pred < close * 0.995``. Chart period 1h per backtest header.

    Changelog:
    - 2026-08-14: Initial port; long-only per executable Pine.
    - 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
      (not in the source) from the actual average entry, and exit latch.

    Managed runtime contract: the long opening goes only through the shared
    capital-fraction decision with the Runtime exposure snapshot. The stop exit
    cancels open orders and closes reduce-only, latching until actually flat with
    nothing pending; no entry on that path.
    """

    def __init__(self, config: LogisticPriceForecastConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_close: float | None = None
        self._net_hist: deque[float] = deque(maxlen=int(config.net_std_length))
        self._close_hist: deque[float] = deque(maxlen=int(config.close_std_length))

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy, sell = self._advance(bar)
        if buy is None:
            return
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        # Long-only: an unexpected net short is closed, never held.
        stop_hit = is_short or (is_long and self._stop_hit(bar.low.as_double()))
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long or is_short):
                return
            is_long = False
        if self._has_pending():
            return
        if sell and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif buy and not is_long:
            self._enter(OrderSide.BUY, close)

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

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _advance(self, bar: Bar) -> tuple[bool | None, bool | None]:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        if self._prev_close is None or self._prev_close == 0.0:
            self._prev_close = close
            return None, None
        roc = (close - self._prev_close) / self._prev_close * 100.0
        self._prev_close = close
        volume_net = volume if roc > 0.0 else -volume
        self._net_hist.append(volume_net)
        self._close_hist.append(close)
        ns = int(self.config.net_std_length)
        cs = int(self.config.close_std_length)
        if len(self._net_hist) < ns or len(self._close_hist) < cs:
            return None, None
        net_seq = list(self._net_hist)
        ns_len = int(self.config.net_sma_length)
        sma_window = net_seq[-ns_len:]
        net_mean = sum(sma_window) / len(sma_window)
        std_window = net_seq[-ns:]
        std_mean = sum(std_window) / len(std_window)
        net_var = sum((x - std_mean) ** 2 for x in std_window) / len(std_window)
        net_std = math.sqrt(net_var)
        z = net_mean / net_std if net_std != 0.0 else 0.0
        close_seq = list(self._close_hist)[-cs:]
        c_mean = sum(close_seq) / len(close_seq)
        c_var = sum((x - c_mean) ** 2 for x in close_seq) / len(close_seq)
        std = math.sqrt(c_var)
        pred = _logistic_pred(close, std, z)
        buy = pred > close * float(self.config.entry_mult)
        sell = pred < close * float(self.config.exit_mult)
        return buy, sell

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_close = None
        self._net_hist.clear()
        self._close_hist.clear()
        self._exit_pending = False
