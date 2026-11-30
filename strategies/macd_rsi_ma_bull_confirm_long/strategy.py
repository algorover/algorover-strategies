from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "macd-rsi-ma-bull-confirm-long"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def signal_line(self) -> float:
        return self.signal.value

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if self.fast.initialized and self.slow.initialized:
            self.line = float(self.fast.value) - float(self.slow.value)
            self.signal.update_raw(self.line)


class MacdRsiMaBullConfirmLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_threshold: PositiveInt = 50
    ma50_length: PositiveInt = 50
    ma200_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.02
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdRsiMaBullConfirmLong(Strategy):
    """MACD cross plus RSI and MA50/MA200 bull filter, long-only bracket.

    FMZ index 3076 (Multi-Technical-Indicator-Momentum-MA-Trend-Following-Strategy.md).
    Entry on ``crossover(macd, signal)`` with ``rsi > threshold`` and ``ma50 > ma200``.
    Percent stop and first take-profit; Pine dual TP2 at 3% approximated by
    single TP1 exit in netting mode. Source ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL``.

    Strategy Refactor V3: the long entry goes only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``); brackets are set only for a submitted entry.
    After a restart without bracket state they are rebuilt from the actual average entry;
    a net long without a strategy position record is closed. Bracket exits latch until
    flat with nothing pending. The engine RSI is 0-1 while ``rsi_threshold`` is 0-100;
    that source comparison is kept unchanged.
    """

    def __init__(self, config: MacdRsiMaBullConfirmLongConfig) -> None:
        super().__init__(config)
        if config.ma50_length >= config.ma200_length:
            raise ValueError("ma50_length must be less than ma200_length")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _Macd(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        self._rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self._ma50 = SimpleMovingAverage(config.ma50_length)
        self._ma200 = SimpleMovingAverage(config.ma200_length)
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if risk_hit:
            self._clear_brackets()
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return

        buy = self._advance(bar, trade=True)
        if buy and not is_long:
            self._open(bar.close.as_double())

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart without bracket state: rebuild the percent brackets from the actual entry.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._set_brackets(entry)
        return self._bracket_hit(high, low)

    def _set_brackets(self, entry: float) -> None:
        self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct))
        self._take_profit_price = entry * (1.0 + float(self.config.take_profit_pct))

    def _bracket_hit(self, high: float, low: float) -> bool:
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _open(self, close: float) -> None:
        if self._enter(OrderSide.BUY, close):
            self._set_brackets(close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._clear_brackets()

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        prior_macd = self._prev_macd
        prior_signal = self._prev_signal
        self._macd.update_raw(close)
        self._rsi.update_raw(close)
        self._ma50.update_raw(close)
        self._ma200.update_raw(close)
        if not (
            self._macd.initialized
            and self._rsi.initialized
            and self._ma50.initialized
            and self._ma200.initialized
        ):
            if self._macd.initialized:
                self._prev_macd = self._macd.line
                self._prev_signal = self._macd.signal_line
            return False

        macd_line = self._macd.line
        signal_line = self._macd.signal_line
        buy = False
        if trade:
            cross = crossed_over(prior_macd, prior_signal, macd_line, signal_line)
            bullish = float(self._ma50.value) > float(self._ma200.value)
            buy = cross and float(self._rsi.value) > float(self.config.rsi_threshold) and bullish
        self._prev_macd = macd_line
        self._prev_signal = signal_line
        return buy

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._clear_brackets()
        self._exit_pending = False
