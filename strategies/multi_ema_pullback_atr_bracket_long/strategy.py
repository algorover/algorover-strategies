from __future__ import annotations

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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-ema-pullback-atr-bracket-long"


class MultiEmaPullbackAtrBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_20_length: PositiveInt = 20
    ema_21_length: PositiveInt = 21
    ema_50_length: PositiveInt = 50
    ema_100_length: PositiveInt = 100
    ema_200_length: PositiveInt = 200
    atr_length: PositiveInt = 14
    stop_loss_atr_mult: PositiveFloat = 1.5
    take_profit_atr_mult: PositiveFloat = 3.5
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiEmaPullbackAtrBracketLong(Strategy):
    """Four-EMA stack pullback long with entry-fixed ATR brackets.

    FMZ index 3861 (Multi-EMA-Trend-Following-Strategy-with-Dynamic-ATR-Targets.md).
    Long when EMA(20)>EMA(50)>EMA(100)>EMA(200) and price pulls back between EMA(21)
    and EMA(50). Entry-fixed stop at 1.5×ATR and take-profit at 3.5×ATR. Single
    position only. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The entry-fixed ATR bracket
    (the source loss exit) is armed when the entry is submitted; a bracket hit, a
    position with no armed bracket or no strategy position record (e.g. after a
    restart), or an unexpected short cancels open orders and closes reduce-only, latched
    until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, unarmed-position
    protection and exit latch.
    """

    def __init__(self, config: MultiEmaPullbackAtrBracketLongConfig) -> None:
        super().__init__(config)
        lengths = (
            config.ema_20_length,
            config.ema_21_length,
            config.ema_50_length,
            config.ema_100_length,
            config.ema_200_length,
        )
        if not all(lengths[i] <= lengths[i + 1] for i in range(len(lengths) - 1)):
            raise ValueError("EMA lengths must be non-decreasing")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema20 = ExponentialMovingAverage(int(config.ema_20_length))
        self._ema21 = ExponentialMovingAverage(int(config.ema_21_length))
        self._ema50 = ExponentialMovingAverage(int(config.ema_50_length))
        self._ema100 = ExponentialMovingAverage(int(config.ema_100_length))
        self._ema200 = ExponentialMovingAverage(int(config.ema_200_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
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

        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short is closed rather than held.
        risk_exit = is_short or (is_long and self._exit_hit(high, low))

        long_sig = self._advance(bar, trade=True)
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if is_long or self._has_pending() or not long_sig:
            return
        self._enter(OrderSide.BUY, bar.close.as_double())

    def _exit_hit(self, high: float, low: float) -> bool:
        if self._strategy_position() is None or self._stop_price <= 0.0:
            # No strategy record or no armed bracket (e.g. restart): exit rather than hold.
            return True
        return self._bracket_hit(high=high, low=low)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        self._ema20.update_raw(close)
        self._ema21.update_raw(close)
        self._ema50.update_raw(close)
        self._ema100.update_raw(close)
        self._ema200.update_raw(close)
        self._atr.handle_bar(bar)

        if not trade:
            return False
        if (
            not self._ema20.initialized
            or not self._ema21.initialized
            or not self._ema50.initialized
            or not self._ema100.initialized
            or not self._ema200.initialized
            or not self._atr.initialized
        ):
            return False

        ema20 = float(self._ema20.value)
        ema50 = float(self._ema50.value)
        ema100 = float(self._ema100.value)
        ema200 = float(self._ema200.value)
        ema21 = float(self._ema21.value)
        stack = ema20 > ema50 > ema100 > ema200
        pullback = close <= ema21 and close >= ema50
        return stack and pullback

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _clear_exit_state(self) -> None:
        self._clear_brackets()

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_exit_state()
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _strategy_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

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
        atr = float(self._atr.value)
        self._stop_price = price - float(self.config.stop_loss_atr_mult) * atr
        self._take_profit_price = price + float(self.config.take_profit_atr_mult) * atr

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
        self._ema20.reset()
        self._ema21.reset()
        self._ema50.reset()
        self._ema100.reset()
        self._ema200.reset()
        self._atr.reset()
        self._exit_pending = False
        self._clear_brackets()
