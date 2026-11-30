from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "vortex-histogram-micro-ema-long"


class _PineSma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._buf: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, sample: float) -> float | None:
        self._buf.append(sample)
        if len(self._buf) < self._length:
            return None
        self.value = sum(self._buf) / self._length
        return self.value

    def reset(self) -> None:
        self._buf.clear()
        self.value = None


class _PineEma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, sample: float) -> float | None:
        if self.value is None:
            self._seed.append(sample)
            if len(self._seed) < self._length:
                return None
            self.value = sum(self._seed) / self._length
            return self.value
        alpha = 2.0 / (self._length + 1.0)
        self.value = alpha * sample + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class VortexHistogramMicroEmaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_length: PositiveInt = 6
    long_length: PositiveInt = 27
    longer_length: PositiveInt = 72
    longest_length: PositiveInt = 234
    hist_fractal: PositiveFloat = 3.0
    longhist_fractal: PositiveFloat = 2.0
    longesthist_fractal: PositiveFloat = 4.0
    micro_ema_length: PositiveInt = 6
    warmup_days: PositiveInt = 300
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VortexHistogramMicroEmaLong(Strategy):
    """Vortex histogram micro-EMA long entries with zero-cross exits.

    FMZ index 4879 (The-Vortex-Oscillator-Trend-Following-Strategy.md). Executable
    Pine averages scaled SMA-spread histograms into ``vortexhist``, smooths with a
    micro EMA, and opens long on ``xmicroup`` / closes on ``xmicrodown``. Pine
    ``limit=low`` entries are approximated with market orders. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``. ``notional_fraction`` replaces Pine fixed qty=1.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    Added loss exit (not in the source): a completed-bar breach of ``stop_loss_pct`` from
    the actual average fill (``avg_px_open``) cancels open orders and closes reduce-only
    through a persistent latch until flat with nothing pending; a position without a
    strategy record is closed the same way.
    Long only: entries only while flat with nothing pending.
    """

    def __init__(self, config: VortexHistogramMicroEmaLongConfig) -> None:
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
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._short_sma = _PineSma(int(config.short_length))
        self._long_sma = _PineSma(int(config.long_length))
        self._longer_sma = _PineSma(int(config.longer_length))
        self._longest_sma = _PineSma(int(config.longest_length))
        self._micro_ema = _PineEma(int(config.micro_ema_length))
        self._prev_vortexhist: float | None = None
        self._prev_micro: float | None = None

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar=bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        if signals["exit"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif signals["entry"] and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(self, *, bar: Bar, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        short = self._short_sma.update(close)
        long = self._long_sma.update(close)
        longer = self._longer_sma.update(close)
        longest = self._longest_sma.update(close)
        if short is None or long is None or longer is None or longest is None:
            return None

        hist = short - long
        longhist = short - longer
        longesthist = short - longest
        vortexhist = (
            (hist / float(self.config.hist_fractal))
            + (longhist / float(self.config.longhist_fractal))
            + (longesthist / float(self.config.longesthist_fractal))
        ) / 3.0
        micro = self._micro_ema.update(vortexhist)
        if micro is None:
            return None

        entry = exit_sig = False
        if trade and self._prev_vortexhist is not None and self._prev_micro is not None:
            microup = _crossed_over(self._prev_vortexhist, self._prev_micro, vortexhist, micro)
            microdown = _crossed_under(self._prev_vortexhist, self._prev_micro, vortexhist, micro)
            crossover_calc = vortexhist > 0.0 and self._prev_vortexhist < 0.0
            crossunder_calc = vortexhist < 0.0 and self._prev_vortexhist > 0.0
            entry = (microup and vortexhist >= 0.0) or crossover_calc
            exit_sig = (microdown and vortexhist >= 0.0) or crossunder_calc

        self._prev_vortexhist = vortexhist
        self._prev_micro = micro
        return {"entry": entry, "exit": exit_sig}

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        for sma in (
            self._short_sma,
            self._long_sma,
            self._longer_sma,
            self._longest_sma,
        ):
            sma.reset()
        self._micro_ema.reset()
        self._prev_vortexhist = None
        self._prev_micro = None
