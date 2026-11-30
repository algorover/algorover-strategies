from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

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

STRATEGY_SLUG = "london-momentum-doji-bracket-flip"
_LONDON = ZoneInfo("Europe/London")


class LondonMomentumDojiBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 0.25
    take_profit_pct: PositiveFloat = 0.75
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LondonMomentumDojiBracketFlip(Strategy):
    """London-session momentum breakout with doji filter and daily TP lockout.

    FMZ index 5750 (Advanced-Quantitative-Trading-Strategy-Automated-Execution-System-
    Based-on-Intraday-Momentum-and-Risk-Management.md). Long when high breaks prior
    high with bullish non-doji candle; short mirrored on low break. Trades only when
    London hour != 0 and < 19; skips consecutive raw signals; blocks new entries after
    a take-profit hit for the London calendar day. Pine XAUUSD ``$5/$15`` brackets
    converted to ``0.25%/0.75%`` of entry. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Entries are taken only when flat.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. Bracket levels are rebuilt every
    bar from the actual average entry price of the cached position (restart-safe);
    a breach cancels open orders and closes reduce-only through a persistent latch
    until actually flat with nothing pending, with no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill brackets
    checked on completed bars and exit latch.
    """

    def __init__(self, config: LondonMomentumDojiBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        if not 0.0 < config.take_profit_pct < 100.0:
            raise ValueError("take_profit_pct must be in (0, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_buy_raw = False
        self._prev_sell_raw = False
        self._london_day = ""
        self._daily_tp_hit = False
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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = False
        if in_position:
            exit_hit, tp_hit = self._bracket_hit(
                bar.high.as_double(), bar.low.as_double(), is_long=is_long,
            )
            if tp_hit:
                self._daily_tp_hit = True

        long_entry, short_entry = self._advance(bar, trade=True)

        london_dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=_LONDON)
        london_hour = london_dt.hour
        trading_allowed = london_hour != 0 and london_hour < 19
        day_key = london_dt.strftime("%Y-%m-%d")
        if day_key != self._london_day:
            self._london_day = day_key
            self._daily_tp_hit = False

        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._has_pending():
            return
        if in_position or not trading_allowed or self._daily_tp_hit:
            return

        close = bar.close.as_double()
        if long_entry:
            self._enter(OrderSide.BUY, close)
        elif short_entry:
            self._enter(OrderSide.SELL, close)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> tuple[bool, bool]:
        """Return (exit, take_profit) from the actual average fill; restart-safe (cache)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True, False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True, False
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if is_long:
            stop_hit = low * 100.0 <= entry * (100.0 - sl)
            tp_hit = high * 100.0 >= entry * (100.0 + tp)
        else:
            stop_hit = high * 100.0 >= entry * (100.0 + sl)
            tp_hit = low * 100.0 <= entry * (100.0 - tp)
        return stop_hit or tp_hit, tp_hit

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_high = self._prev_high
        prev_low = self._prev_low

        upper_shadow = high - max(open_, close)
        lower_shadow = min(open_, close) - low
        body = abs(close - open_)
        is_doji = (upper_shadow + lower_shadow) > body

        buy_raw = False
        sell_raw = False
        if prev_high is not None and prev_low is not None:
            buy_raw = (
                high > prev_high
                and low >= prev_low
                and close > open_
                and not is_doji
            )
            sell_raw = (
                low < prev_low
                and high <= prev_high
                and close < open_
                and not is_doji
            )

        buy_signal = buy_raw and not self._prev_buy_raw
        sell_signal = sell_raw and not self._prev_sell_raw
        self._prev_buy_raw = buy_raw
        self._prev_sell_raw = sell_raw
        self._prev_high = high
        self._prev_low = low

        if not trade or prev_high is None:
            return False, False
        return buy_signal, sell_signal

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_high = None
        self._prev_low = None
        self._prev_buy_raw = False
        self._prev_sell_raw = False
        self._london_day = ""
        self._daily_tp_hit = False
        self._exit_pending = False
