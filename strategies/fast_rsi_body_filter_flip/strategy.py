from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class FastRsiBodyFilterFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 7
    rsi_limit: PositiveInt = 25
    rsi_bars: PositiveInt = 1
    open_color_bars: PositiveInt = 4
    close_color_bars: PositiveInt = 1
    open_body_min_pct: PositiveFloat = 20.0
    close_body_min_pct: PositiveFloat = 50.0
    body_avg_period: PositiveInt = 10
    allow_long: bool = True
    allow_short: bool = True
    use_open_color_filter: bool = True
    use_close_color_filter: bool = True
    use_open_body_filter: bool = True
    use_close_body_filter: bool = True
    use_close_norma_filter: bool = True
    use_martingale: bool = True
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 30


class FastRsiBodyFilterFlip(Strategy):
    """Fast inverted-band RSI with candle filters and optional martingale.

    FMZ index 3404 (Fast-RSI-Risk-Control-Compound-Futures-Trading-Strategy.md).
    RSI bands at 25/75 (inverted); long on oversold + bear-bar stack, short on
    overbought + bull-bar stack; exit on aligned bar + mid-band RSI + body filter.
    Martingale doubles size after losing exit when enabled. Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``. ``notional_fraction`` replaces percent-of-equity.
    """

    def __init__(self, config: FastRsiBodyFilterFlipConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._up_rma: float | None = None
        self._dn_rma: float | None = None
        self._body_sma_sum: float = 0.0
        self._body_window: deque[float] = deque(maxlen=int(config.body_avg_period))
        self._rsidn_window: deque[int] = deque(maxlen=int(config.rsi_bars))
        self._rsiup_window: deque[int] = deque(maxlen=int(config.rsi_bars))
        self._gbar_window: deque[int] = deque(maxlen=int(config.open_color_bars))
        self._rbar_window: deque[int] = deque(maxlen=int(config.open_color_bars))
        self._size_mult: float = 1.0
        self._prev_close: float | None = None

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
        sig = self._advance(bar)
        if sig is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        avg_entry = self._avg_entry()

        up = (
            sig["openrbarok"]
            and sig["rsidnok"]
            and sig["openbodyok"]
            and (avg_entry is None or close < avg_entry)
        )
        dn = (
            sig["opengbarok"]
            and sig["rsiupok"]
            and sig["openbodyok"]
            and (avg_entry is None or close > avg_entry)
        )
        exit_sig = sig["exit"]

        if up and self.config.allow_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
        elif dn and self.config.allow_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)

        if exit_sig:
            avg_entry = self._avg_entry()
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
            profitable = (is_long and avg_entry and close > avg_entry) or (
                is_short and avg_entry and close < avg_entry
            )
            if self.config.use_martingale:
                if not profitable and (is_long or is_short):
                    self._size_mult *= 2.0
                elif profitable:
                    self._size_mult = 1.0
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> dict[str, bool | float] | None:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        prev_close = self._prev_close
        change = 0.0 if prev_close is None else close - prev_close
        self._prev_close = close

        up_chg = max(change, 0.0)
        dn_chg = -min(change, 0.0)
        self._up_rma = rma_next(self._up_rma, up_chg, int(self.config.rsi_period))
        self._dn_rma = rma_next(self._dn_rma, dn_chg, int(self.config.rsi_period))
        if self._up_rma is None or self._dn_rma is None:
            return None

        if self._dn_rma == 0.0:
            rsi = 100.0
        elif self._up_rma == 0.0:
            rsi = 0.0
        else:
            rsi = 100.0 - (100.0 / (1.0 + self._up_rma / self._dn_rma))

        uplimit = 100.0 - float(self.config.rsi_limit)
        dnlimit = float(self.config.rsi_limit)
        rsidn = 1 if rsi < dnlimit else 0
        rsiup = 1 if rsi > uplimit else 0
        self._rsidn_window.append(rsidn)
        self._rsiup_window.append(rsiup)
        rsidnok = len(self._rsidn_window) == int(self.config.rsi_bars) and all(self._rsidn_window)
        rsiupok = len(self._rsiup_window) == int(self.config.rsi_bars) and all(self._rsiup_window)

        body = abs(close - open_)
        self._body_window.append(body)
        if len(self._body_window) < int(self.config.body_avg_period):
            return None
        abody = sum(self._body_window) / len(self._body_window)
        openbodyok = body >= abody / 100.0 * float(self.config.open_body_min_pct) or not self.config.use_open_body_filter
        closebodyok = body >= abody / 100.0 * float(self.config.close_body_min_pct) or not self.config.use_close_body_filter

        bar_dir = 1 if close > open_ else (-1 if close < open_ else 0)
        self._gbar_window.append(1 if bar_dir == 1 else 0)
        self._rbar_window.append(1 if bar_dir == -1 else 0)
        opengbarok = (
            len(self._gbar_window) == int(self.config.open_color_bars)
            and all(self._gbar_window)
        ) or not self.config.use_open_color_filter
        openrbarok = (
            len(self._rbar_window) == int(self.config.open_color_bars)
            and all(self._rbar_window)
        ) or not self.config.use_open_color_filter

        is_long, is_short = self._position_flags()
        closebarok = (
            (is_long and bar_dir == 1)
            or (is_short and bar_dir == -1)
            or not self.config.use_close_color_filter
        )
        norma = (dnlimit < rsi < uplimit) or not self.config.use_close_norma_filter
        exit_sig = closebarok and norma and closebodyok and (is_long or is_short)

        return {
            "rsi": rsi,
            "rsidnok": rsidnok,
            "rsiupok": rsiupok,
            "openbodyok": openbodyok,
            "opengbarok": opengbarok,
            "openrbarok": openrbarok,
            "exit": exit_sig,
        }

    def _position_flags(self) -> tuple[bool, bool]:
        portfolio = self.portfolio
        if portfolio is None:
            return False, False
        return (
            portfolio.is_net_long(self.config.instrument_id),
            portfolio.is_net_short(self.config.instrument_id),
        )

    def _avg_entry(self) -> float | None:
        cache = self.cache
        if cache is None:
            return None
        positions = cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = (
            balance.as_double()
            * self.config.notional_fraction
            * self._size_mult
            / (price * float(self.instrument.multiplier))
        )
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._up_rma = None
        self._dn_rma = None
        self._body_window.clear()
        self._rsidn_window.clear()
        self._rsiup_window.clear()
        self._gbar_window.clear()
        self._rbar_window.clear()
        self._size_mult = 1.0
        self._prev_close = None
