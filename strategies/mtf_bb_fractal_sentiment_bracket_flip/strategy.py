from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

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


STRATEGY_SLUG = "mtf-bb-fractal-sentiment-bracket-flip"


def _fractal_reject_up(
    series: list[float],
    levels: list[float],
    *,
    fourth_level: float | None = None,
) -> bool:
    if len(series) < 4 or len(levels) < 3:
        return False
    level3 = fourth_level if fourth_level is not None else levels[3]
    if len(levels) < 4 and fourth_level is None:
        return False
    return (
        series[0] > levels[0]
        and series[1] < levels[1]
        and series[2] > levels[2]
        and series[3] > level3
    )


def _fractal_reject_down(series: list[float], levels: list[float]) -> bool:
    if len(series) < 4 or len(levels) < 4:
        return False
    return series[0] < levels[0] and series[1] > levels[1] and series[2] < levels[2] and series[3] < levels[3]


class _BbFeed:
    def __init__(self, length: int, mult: float) -> None:
        self._length = length
        self._mult = mult
        self._closes: deque[float] = deque(maxlen=length)
        self._series_hist: deque[float] = deque(maxlen=4)
        self._basis_hist: deque[float] = deque(maxlen=4)
        self._upper_hist: deque[float] = deque(maxlen=4)
        self._lower_hist: deque[float] = deque(maxlen=4)
        self.close = 0.0
        self.basis = 0.0
        self.upper = 0.0
        self.lower = 0.0

    def update(self, close: float) -> None:
        self.close = close
        self._closes.append(close)
        if len(self._closes) < self._length:
            return
        values = list(self._closes)
        basis = sum(values) / self._length
        dev = pstdev(values) * self._mult
        self.basis = basis
        self.upper = basis + dev
        self.lower = basis - dev
        self._series_hist.appendleft(close)
        self._basis_hist.appendleft(basis)
        self._upper_hist.appendleft(self.upper)
        self._lower_hist.appendleft(self.lower)

    @property
    def ready(self) -> bool:
        return len(self._closes) >= self._length and len(self._series_hist) >= 4

    def series(self) -> list[float]:
        return list(self._series_hist)

    def upper_levels(self) -> list[float]:
        return list(self._upper_hist)

    def lower_levels(self) -> list[float]:
        return list(self._lower_hist)

    def basis_levels(self) -> list[float]:
        return list(self._basis_hist)


class MtfBbFractalSentimentBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sentiment_instrument_id: InstrumentId = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 1.5
    exit_move_pct: PositiveFloat = 0.8333333
    ltf_1m_spec: str = "1-MINUTE-LAST-EXTERNAL"
    ltf_3m_spec: str = "3-MINUTE-LAST-EXTERNAL"
    ltf_5m_spec: str = "5-MINUTE-LAST-EXTERNAL"
    sentiment_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfBbFractalSentimentBracketFlip(Strategy):
    """Multi-interval Bollinger fractal entries with BTC 5m sentiment filter.

    2026-08-18 review: BTC sentiment uses locked BTC 5m feed with 1x stdev; 5m long fractal
    bar-3 compares ``basis5m`` per executable Pine.

    FMZ index 4043 (Multi-timeframe-Bollinger-Bands-Crypto-Strategy.md). Pine uses
    1m/3m/5m Bollinger bands (SMA 20, stdev 1.5); ``basis15m`` follows executable Pine
    and uses the 5m series. Long on lower-band fractal rejection with bull BTC 5m upper-band
    signal; short on upper-band fractal with bear signal. Exit when 1m move times 30 exceeds
    25% (0.833% price change). Source ``period: 1h`` on ``1-HOUR-LAST-EXTERNAL`` plus
    1/3/5-minute feeds on the trade instrument and BTC 5m sentiment.

    Strategy Refactor V3: the entry goes only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The sentiment feed must be the traded
    instrument itself (every preset variant already does this), so the package stays a
    single-market strategy. The symmetric ``exit_move_pct`` exit is kept; when its entry
    reference is missing (e.g. after a restart) it is rebuilt from the actual average
    entry, and a net position without a strategy position record is closed. Exits latch
    until flat with nothing pending.
    """

    def __init__(self, config: MtfBbFractalSentimentBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if str(config.sentiment_instrument_id) != str(config.instrument_id):
            raise ValueError("sentiment_instrument_id must equal instrument_id (single market)")
        if not 0.01 <= config.exit_move_pct < 100:
            raise ValueError("exit_move_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        mult = float(config.bb_mult)
        self._feeds = {
            "1m": _BbFeed(length, mult),
            "3m": _BbFeed(length, mult),
            "5m": _BbFeed(length, mult),
            "btc5m": _BbFeed(length, 1.0),
        }
        self._bar_types = {
            "1m": BarType.from_str(f"{config.instrument_id}-{config.ltf_1m_spec}"),
            "3m": BarType.from_str(f"{config.instrument_id}-{config.ltf_3m_spec}"),
            "5m": BarType.from_str(f"{config.instrument_id}-{config.ltf_5m_spec}"),
        }
        self._sentiment_bar_type = BarType.from_str(
            f"{config.sentiment_instrument_id}-{config.sentiment_bar_spec}",
        )
        self._btc_signal = "flat"
        self._entry_price = 0.0
        self._chart_close = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in {
            self.signal_bar_type,
            self._sentiment_bar_type,
            *self._bar_types.values(),
        }:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._on_feed(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        self._on_feed(bar, trade=True)

    def _on_feed(self, bar: Bar, *, trade: bool) -> None:
        key = next((k for k, bt in self._bar_types.items() if bt == bar.bar_type), None)
        close = bar.close.as_double()
        if bar.bar_type == self._sentiment_bar_type:
            self._feeds["btc5m"].update(close)
        if key is not None:
            self._feeds[key].update(close)
            if key == "1m" and trade:
                self._check_exit(close)
        if bar.bar_type == self.signal_bar_type:
            self._chart_close = close
            if trade:
                self._evaluate_entries()

    def _update_btc_signal(self) -> None:
        feed = self._feeds["btc5m"]
        if not feed.ready:
            return
        series = feed.series()
        upper = feed.upper_levels()
        if _fractal_reject_down(series, upper):
            self._btc_signal = "Bear"
        elif _fractal_reject_up(series, upper):
            self._btc_signal = "Bull"

    def _evaluate_entries(self) -> None:
        self._update_btc_signal()
        f1 = self._feeds["1m"]
        f3 = self._feeds["3m"]
        f5 = self._feeds["5m"]
        if not all(feed.ready for feed in (f1, f3, f5)):
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if self._has_pending() or is_long or is_short:
            return

        src = self._chart_close
        basis5 = f5.basis_levels()
        lower_fractal = _fractal_reject_up(f3.series(), f3.lower_levels()) or (
            len(basis5) >= 4
            and _fractal_reject_up(
                f5.series(),
                f5.lower_levels(),
                fourth_level=basis5[3],
            )
        )
        upper_fractal = _fractal_reject_down(f3.series(), f3.upper_levels()) or _fractal_reject_down(
            f5.series(),
            f5.upper_levels(),
        )
        basis15 = f5.basis_levels()

        if (
            lower_fractal
            and self._btc_signal == "Bull"
            and src > f1.lower
            and len(basis15) > 0
            and src > basis15[0]
        ):
            self._enter(OrderSide.BUY, src)
            self._entry_price = src
        elif (
            upper_fractal
            and self._btc_signal == "Bear"
            and src < f1.upper
            and len(basis15) > 0
            and src < basis15[0]
        ):
            self._enter(OrderSide.SELL, src)
            self._entry_price = src

    def _check_exit(self, close_1m: float) -> None:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            self._latch_exit(in_position)
            return
        if not in_position:
            self._entry_price = 0.0
            return
        positions = self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._entry_price = 0.0
            self._latch_exit(True)
            return
        if self._entry_price <= 0.0:
            # Missing entry reference (e.g. restart): rebuild from the actual average entry.
            self._entry_price = float(positions[0].avg_px_open)
            if self._entry_price <= 0.0:
                self._entry_price = 0.0
                self._latch_exit(True)
                return
        move = (close_1m - self._entry_price) / self._entry_price
        threshold = float(self.config.exit_move_pct) / 100.0
        hit = False
        if is_long and (move >= threshold or move <= -threshold):
            hit = True
        elif is_short:
            short_move = (self._entry_price - close_1m) / self._entry_price
            hit = short_move >= threshold or short_move <= -threshold
        if hit:
            self._entry_price = 0.0
            self._latch_exit(True)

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
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        for bar_type in {
            self.signal_bar_type,
            self._sentiment_bar_type,
            *self._bar_types.values(),
        }:
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._btc_signal = "flat"
        self._entry_price = 0.0
        self._chart_close = 0.0
        self._exit_pending = False
