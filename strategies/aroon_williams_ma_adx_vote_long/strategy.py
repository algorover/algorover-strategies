from __future__ import annotations

from collections import deque
from datetime import timedelta
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _highestbars(values: deque[float], length: int) -> int:
    window = list(values)[-length:]
    max_val = max(window)
    for offset in range(len(window) - 1, -1, -1):
        if window[offset] == max_val:
            return offset - (len(window) - 1)
    return 0


def _lowestbars(values: deque[float], length: int) -> int:
    window = list(values)[-length:]
    min_val = min(window)
    for offset in range(len(window) - 1, -1, -1):
        if window[offset] == min_val:
            return offset - (len(window) - 1)
    return 0


def _aroon_oscillator(highs: deque[float], lows: deque[float], length: int) -> float | None:
    lookback = length + 1
    if len(highs) < lookback or len(lows) < lookback:
        return None
    up_bars = _highestbars(highs, lookback)
    down_bars = _lowestbars(lows, lookback)
    upper = 100.0 * (up_bars + length) / length
    lower = 100.0 * (down_bars + length) / length
    return upper - lower


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


class _DmiAdx:
    def __init__(self, di_length: int, adx_smooth: int) -> None:
        self._tr = _WilderRma(di_length)
        self._plus = _WilderRma(di_length)
        self._minus = _WilderRma(di_length)
        self._adx = _WilderRma(adx_smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        plus_di = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus_di = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus_di + minus_di
        dx = abs(plus_di - minus_di) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


class AroonWilliamsMaAdxVoteLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    aroon_length_1: PositiveInt = 264
    aroon_length_2: PositiveInt = 72
    aroon_length_3: PositiveInt = 137
    aroon_length_4: PositiveInt = 62
    bb_length: PositiveInt = 270
    bb_mult: PositiveFloat = 2.0
    williams_length: PositiveInt = 130
    adx_smooth: PositiveInt = 14
    adx_di_length: PositiveInt = 145
    adx2_di_length: PositiveInt = 150
    pos_aroon1_down: float = -85.0
    pos_ma1_short: float = 117.0
    pos_ma1_long: float = 86.0
    pos_williams_down: float = -99.0
    pos_adx_up: float = 14.0
    pos_aroon2_up: float = -39.0
    pos_bb_up: float = 120.0
    pos_aroon3_up: float = 99.0
    pos_ma2_short: float = 88.0
    pos_ma2_long: float = 96.0
    pos_adx2_up: float = 9.0
    pos_aroon4_down: float = 35.0
    vote_threshold: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 24
    warmup_days: PositiveInt = 400


class AroonWilliamsMaAdxVoteLong(Strategy):
    """Multi-indicator vote long-only with close on sell vote sum.

    FMZ index 5589 (Aroon-Williams-MA-BB-ADX-Powerful-Multi-indicator-Strategy.md).
    Pine ``strategy.entry("L", long)`` when five weighted buy votes sum to >=3;
    ``strategy.close("L")`` when five weighted sell votes sum to >=3. MA vote legs
    compare Pine position-index inputs (117>86 / 88<96), not live MA crosses.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: AroonWilliamsMaAdxVoteLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        max_len = max(
            int(config.aroon_length_1),
            int(config.aroon_length_2),
            int(config.aroon_length_3),
            int(config.aroon_length_4),
            int(config.bb_length),
            int(config.williams_length),
        )
        self._highs: deque[float] = deque(maxlen=max_len + 5)
        self._lows: deque[float] = deque(maxlen=max_len + 5)
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._dmi = _DmiAdx(int(config.adx_di_length), int(config.adx_smooth))
        self._dmi2 = _DmiAdx(int(config.adx2_di_length), int(config.adx_smooth))
        self._entry_price = 0.0
        self._hold_bars = 0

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
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        buy, sell = signals
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        close = bar.close.as_double()
        if self._flatten_if_risk_exit(close, is_long=is_long, is_short=False):
            return
        if buy and not is_long:
            self._enter(OrderSide.BUY, close)
        elif sell and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_risk_state()

    def _williams_r(self) -> float | None:
        length = int(self.config.williams_length)
        if len(self._highs) < length or len(self._lows) < length:
            return None
        upper = max(list(self._highs)[-length:])
        lower = min(list(self._lows)[-length:])
        close = self._closes[-1]
        span = upper - lower
        if span == 0.0:
            return 0.0
        return 100.0 * (close - upper) / span

    def _bb_basis(self) -> float | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)[-bb_len:]
        return sum(window) / bb_len

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._dmi.update(high, low, close)
        self._dmi2.update(high, low, close)

        osc1 = _aroon_oscillator(self._highs, self._lows, int(self.config.aroon_length_1))
        osc2 = _aroon_oscillator(self._highs, self._lows, int(self.config.aroon_length_2))
        osc3 = _aroon_oscillator(self._highs, self._lows, int(self.config.aroon_length_3))
        osc4 = _aroon_oscillator(self._highs, self._lows, int(self.config.aroon_length_4))
        williams = self._williams_r()
        basis = self._bb_basis()
        if (
            osc1 is None
            or osc2 is None
            or osc3 is None
            or osc4 is None
            or williams is None
            or basis is None
            or not self._dmi.initialized
            or not self._dmi2.initialized
        ):
            return None

        cfg = self.config
        long_vote = 0
        if osc1 <= float(cfg.pos_aroon1_down):
            long_vote += 1
        if float(cfg.pos_ma1_short) > float(cfg.pos_ma1_long):
            long_vote += 3
        if williams <= float(cfg.pos_williams_down):
            long_vote += 1
        if self._dmi.adx >= float(cfg.pos_adx_up):
            long_vote -= 1
        if osc2 >= float(cfg.pos_aroon2_up):
            long_vote -= 1

        short_vote = 0
        if close > basis:
            short_vote += 1
        if osc3 >= float(cfg.pos_aroon3_up):
            short_vote += 1
        if float(cfg.pos_ma2_short) < float(cfg.pos_ma2_long):
            short_vote += 3
        if self._dmi2.adx >= float(cfg.pos_adx2_up):
            short_vote -= 2
        if osc4 <= float(cfg.pos_aroon4_down):
            short_vote -= 1

        buy = long_vote >= int(cfg.vote_threshold)
        sell = short_vote >= int(cfg.vote_threshold)
        if not trade:
            return None
        return buy, sell

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)
        self._hold_bars = 0

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0
        self._hold_bars = 0

    def _risk_exit(self, close: float, *, is_long: bool) -> bool:
        if self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            stop_hit = close <= self._entry_price * (1.0 - stop_ratio)
        else:
            stop_hit = close >= self._entry_price * (1.0 + stop_ratio)
        return stop_hit or self._hold_bars >= int(self.config.max_hold_bars)

    def _flatten_if_risk_exit(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        if not (is_long or is_short):
            self._clear_risk_state()
            return False
        self._hold_bars += 1
        if not self._risk_exit(close, is_long=is_long):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_risk_state()
        return True

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        self._mark_entry(price)

    def _qty(self, price: float):
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity, current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="aroon-williams-ma-adx-vote-long", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="aroon-williams-ma-adx-vote-long", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "actual_notional": minimums.actual_notional, "quantity": quantity.as_double()})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._clear_risk_state()
