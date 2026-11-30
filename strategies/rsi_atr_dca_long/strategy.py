from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-atr-dca-long"


class RsiAtrDcaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    oversold: float = 30.0
    atr_length: PositiveInt = 14
    atr_risk_mult: PositiveFloat = 2.0
    take_profit_atr_mult: PositiveFloat = 3.0
    max_entries: PositiveInt = 4
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.075
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiAtrDcaLong(Strategy):
    """RSI oversold DCA long with ATR take-profit from average entry.

    FMZ index 3518 (Multi-Level-Dynamic-Cost-Averaging-Swing-Trading-Strategy-Based-on-
    RSI-and-ATR.md). Buy while ``rsi < 30`` up to ``maxEntries``; exit when
    ``close >= avgEntry + takeProfitATR * atr``. Pine ``riskPerTrade/(2*ATR)`` share
    sizing → equal legs from cycle-start frozen equity capped at ``notional_fraction``
    total (``leg_fraction = notional_fraction / max_entries``). Long-only.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    2026-08-14 review: increment leg count only after a qty is submitted.

    Strategy Refactor V3: each DCA leg is one exposure-increasing order sized by the shared
    managed capital-fraction decision with the Runtime exposure snapshot (replacing the
    frozen cycle-equity ``notional_fraction / max_entries`` legs); legs are one per bar
    after the previous order completed, so the snapshot counts every earlier leg, and the
    source bound ``max_entries`` must satisfy ``order_fraction x max_entries <= envelope``.
    The source has no loss exit, so ``stop_loss_pct`` closes when a completed bar breaches
    that distance from the actual average entry. A long without cycle state (restart) or
    without a strategy position record is closed. Risk exits latch until flat with nothing
    pending. The RSI filter compares the Nautilus 0-1 RSI with the 0-100 ``oversold`` level
    exactly as the pre-V3 port did.
    """

    def __init__(self, config: RsiAtrDcaLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * config.max_entries > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_entries exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._entry_count = 0
        self._avg_entry: float | None = None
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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        # A long without DCA cycle state (e.g. after a restart) cannot be managed: close it.
        risk_hit = is_long and (
            self._entry_count == 0
            or self._risk_exit_hit(bar.high.as_double(), bar.low.as_double(), is_long=True)
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if is_long and state["take_profit"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_cycle()
            return
        if self._has_pending():
            return
        if state["buy"] and self._entry_count < int(self.config.max_entries):
            if not self._enter(close):
                return
            self._entry_count += 1
            if self._avg_entry is None:
                self._avg_entry = close
            else:
                self._avg_entry = (
                    self._avg_entry * (self._entry_count - 1) + close
                ) / self._entry_count

    def _reset_cycle(self) -> None:
        self._entry_count = 0
        self._avg_entry = None

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._rsi.update_raw(close)
        self._atr.handle_bar(bar)
        if not self._rsi.initialized or not self._atr.initialized:
            return None
        rsi = float(self._rsi.value)
        atr = float(self._atr.value)
        buy = rsi < float(self.config.oversold)
        take_profit = False
        if self._avg_entry is not None and self._entry_count > 0:
            target = self._avg_entry + float(self.config.take_profit_atr_mult) * atr
            take_profit = close >= target
        if not trade:
            return None
        return {"buy": buy, "take_profit": take_profit}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        return True

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on completed bars."""
        entry = self._average_entry()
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
        self._reset_cycle()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        self._atr.reset()
        self._reset_cycle()
        self._exit_pending = False
