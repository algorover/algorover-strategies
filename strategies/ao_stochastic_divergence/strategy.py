from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, SimpleMovingAverage, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AoStochasticDivergenceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ao_fast_length: PositiveInt = 5
    ao_slow_length: PositiveInt = 34
    stoch_k_length: PositiveInt = 14
    stoch_d_length: PositiveInt = 3
    oversold_threshold: float = 20.0
    overbought_threshold: float = 80.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 6


class AoStochasticDivergence(Strategy):
    """Trade one-bar AO divergence filtered by stochastic extremes.

    The source enters long when close rises while AO falls and both stochastic
    lines are below the oversold threshold. The short signal is symmetric.
    Opposite signals close the current net position before opening the new side.
    The source defines no stop-loss or take-profit behavior.
    """

    def __init__(self, config: AoStochasticDivergenceConfig) -> None:
        super().__init__(config)
        if int(config.ao_fast_length) >= int(config.ao_slow_length):
            raise ValueError("ao_fast_length must be less than ao_slow_length")
        if not 0.0 < float(config.oversold_threshold) < float(config.overbought_threshold) < 100.0:
            raise ValueError("stochastic thresholds must satisfy 0 < oversold < overbought < 100")
        if float(config.order_fraction) > 1.0:
            raise ValueError("order_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._mid_fast = SimpleMovingAverage(int(config.ao_fast_length))
        self._mid_slow = SimpleMovingAverage(int(config.ao_slow_length))
        self._stoch = Stochastics(
            int(config.stoch_k_length),
            int(config.stoch_d_length),
            1,
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._previous_close: float | None = None
        self._previous_ao: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        long_signal, short_signal = self._advance(bar, trade=True)
        if self._has_pending() or (not long_signal and not short_signal):
            return

        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        close = bar.close.as_double()

        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        midpoint = (high + low) / 2.0

        self._mid_fast.update_raw(midpoint)
        self._mid_slow.update_raw(midpoint)
        self._stoch.update_raw(high, low, close)

        ao = None
        if self._mid_fast.initialized and self._mid_slow.initialized:
            ao = float(self._mid_fast.value) - float(self._mid_slow.value)

        long_signal = short_signal = False
        if (
            trade
            and ao is not None
            and self._previous_ao is not None
            and self._previous_close is not None
            and self._stoch.initialized
        ):
            long_signal, short_signal = self.signal_for_values(
                close=close,
                previous_close=self._previous_close,
                ao=ao,
                previous_ao=self._previous_ao,
                stoch_k=float(self._stoch.value_k),
                stoch_d=float(self._stoch.value_d),
                oversold_threshold=float(self.config.oversold_threshold),
                overbought_threshold=float(self.config.overbought_threshold),
            )

        self._previous_close = close
        if ao is not None:
            self._previous_ao = ao
        return long_signal, short_signal

    @staticmethod
    def signal_for_values(
        *,
        close: float,
        previous_close: float,
        ao: float,
        previous_ao: float,
        stoch_k: float,
        stoch_d: float,
        oversold_threshold: float,
        overbought_threshold: float,
    ) -> tuple[bool, bool]:
        """Return the source-equivalent long and short signals."""
        bullish_divergence = close > previous_close and ao < previous_ao
        bearish_divergence = close < previous_close and ao > previous_ao
        oversold = stoch_k < oversold_threshold and stoch_d < oversold_threshold
        overbought = stoch_k > overbought_threshold and stoch_d > overbought_threshold
        return bullish_divergence and oversold, bearish_divergence and overbought

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="ao_stochastic_divergence", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="ao_stochastic_divergence", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def _quantity(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw_quantity = balance.as_double() * float(self.config.order_fraction) / (
            price * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._mid_fast.reset()
        self._mid_slow.reset()
        self._stoch.reset()
        self._previous_close = None
        self._previous_ao = None
