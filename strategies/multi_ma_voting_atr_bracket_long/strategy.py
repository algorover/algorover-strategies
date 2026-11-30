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
from nautilus_trader.indicators import AverageTrueRange, SimpleMovingAverage, WeightedMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-ma-voting-atr-bracket-long"


class _Vwma:
    def __init__(self, length: int) -> None:
        self.length = length
        self._prices: deque[float] = deque(maxlen=length)
        self._volumes: deque[float] = deque(maxlen=length)
        self.value = 0.0
        self.initialized = False

    def update(self, price: float, volume: float) -> None:
        self._prices.append(price)
        self._volumes.append(volume)
        prices = list(self._prices)
        vols = list(self._volumes)
        denom = sum(vols)
        self.value = sum(p * v for p, v in zip(prices, vols, strict=True)) / denom if denom else price
        self.initialized = len(prices) >= self.length

    def reset(self) -> None:
        self._prices.clear()
        self._volumes.clear()
        self.value = 0.0
        self.initialized = False


def _parse_ma_pairs(config: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for chunk in config.split(","):
        part = chunk.strip()
        if not part:
            continue
        fast_text, slow_text = part.lower().split("x", maxsplit=1)
        fast_len = int(round(float(fast_text)))
        slow_len = int(round(float(slow_text)))
        if fast_len >= slow_len:
            raise ValueError(f"fast length must be less than slow length in pair: {part}")
        pairs.append((fast_len, slow_len))
    if not pairs:
        raise ValueError("crossover_pairs must contain at least one fastxslow pair")
    return pairs


class MultiMaVotingAtrBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    crossover_pairs: str = "2x4,3x5,4x6"
    ma_type: str = "WMA"
    atr_period: PositiveInt = 14
    profit_atr_mult: PositiveFloat = 10.0
    loss_atr_mult: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class MultiMaVotingAtrBracketLong(Strategy):
    """Multi fast/slow MA unanimous vote long with ATR bracket exit.

    FMZ index 5549 (Configurable-Multi-MA-Crossover-Voting-System.md).
    Executable Pine uses ``high`` as MA source; all configured fast>slow pairs vote
    long while flat; exit when any pair loses the vote and TP/SL (ATR multiples from
    entry close) is touched. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The source ATR bracket exits only once a pair
    loses the vote, so ``stop_loss_pct`` closes the long when a completed daily low
    breaches that distance from the actual average entry (also after a restart); a net
    position without a strategy position record is closed. Risk exits latch until flat
    with nothing pending. After a restart the ATR bracket is rebuilt from ``avg_px_open``.
    """

    def __init__(self, config: MultiMaVotingAtrBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.loss_atr_mult < 0.1:
            raise ValueError("loss_atr_mult must be at least 0.1")
        ma_type = config.ma_type.upper()
        if ma_type not in {"SMA", "WMA", "VWMA"}:
            raise ValueError(f"Unsupported ma_type: {config.ma_type}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma_type = ma_type
        self._pairs = _parse_ma_pairs(config.crossover_pairs)
        self._atr = AverageTrueRange(int(config.atr_period))
        self._fast_mas: list[SimpleMovingAverage | WeightedMovingAverage | _Vwma] = []
        self._slow_mas: list[SimpleMovingAverage | WeightedMovingAverage | _Vwma] = []
        for fast_len, slow_len in self._pairs:
            if ma_type == "SMA":
                self._fast_mas.append(SimpleMovingAverage(fast_len))
                self._slow_mas.append(SimpleMovingAverage(slow_len))
            elif ma_type == "WMA":
                self._fast_mas.append(WeightedMovingAverage(fast_len))
                self._slow_mas.append(WeightedMovingAverage(slow_len))
            else:
                self._fast_mas.append(_Vwma(fast_len))
                self._slow_mas.append(_Vwma(slow_len))
        self._profit_price = 0.0
        self._loss_price = 0.0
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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
            self._profit_price = self._loss_price = 0.0
        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            if self._loss_price <= 0.0:
                self._rebuild_bracket(state["atr"])
            if (
                state["long_votes"] < state["pair_count"]
                and (
                    high > self._profit_price
                    or low < self._loss_price
                )
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        elif state["enter_long"]:
            self._profit_price = close + float(self.config.profit_atr_mult) * state["atr"]
            self._loss_price = close - float(self.config.loss_atr_mult) * state["atr"]
            if not self._enter(OrderSide.BUY, close):
                self._profit_price = self._loss_price = 0.0

    def _rebuild_bracket(self, atr: float) -> None:
        """After a restart the entry close is unknown: anchor the ATR bracket at avg_px_open."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return
        entry = float(positions[0].avg_px_open)
        self._profit_price = entry + float(self.config.profit_atr_mult) * atr
        self._loss_price = entry - float(self.config.loss_atr_mult) * atr

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _advance(self, bar: Bar, *, trade: bool):
        source = bar.high.as_double()
        volume = bar.volume.as_double()
        self._atr.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        long_votes = 0
        ready = self._atr.initialized
        for fast_ma, slow_ma in zip(self._fast_mas, self._slow_mas, strict=True):
            if self._ma_type == "VWMA":
                assert isinstance(fast_ma, _Vwma) and isinstance(slow_ma, _Vwma)
                fast_ma.update(source, volume)
                slow_ma.update(source, volume)
                fast_val = fast_ma.value
                slow_val = slow_ma.value
                pair_ready = fast_ma.initialized and slow_ma.initialized
            else:
                assert isinstance(fast_ma, (SimpleMovingAverage, WeightedMovingAverage))
                assert isinstance(slow_ma, (SimpleMovingAverage, WeightedMovingAverage))
                fast_ma.update_raw(source)
                slow_ma.update_raw(source)
                fast_val = float(fast_ma.value)
                slow_val = float(slow_ma.value)
                pair_ready = fast_ma.initialized and slow_ma.initialized
            ready = ready and pair_ready
            if pair_ready and fast_val > slow_val:
                long_votes += 1
        if not ready:
            return None
        pair_count = len(self._pairs)
        enter_long = long_votes == pair_count
        if not trade:
            return None
        return {
            "long_votes": long_votes,
            "pair_count": pair_count,
            "enter_long": enter_long,
            "atr": float(self._atr.value),
        }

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
        self._atr.reset()
        for ma in self._fast_mas + self._slow_mas:
            if isinstance(ma, _Vwma):
                ma.reset()
            else:
                ma.reset()
        self._profit_price = 0.0
        self._loss_price = 0.0
        self._exit_pending = False
