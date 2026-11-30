from __future__ import annotations

from collections import deque
from datetime import timedelta
from decimal import Decimal
from math import isfinite

from nautilus_trader.config import NonNegativeFloat
from nautilus_trader.config import NonNegativeInt
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.data import QuoteTick
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_equity
from .entry import EntryMixin
from .risk import RiskMixin

SIGNALS = ("momentum", "ema", "trend")
BAND_MODES = ("hold", "flat")


class CheetahConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str
    signal: str
    lookback: PositiveInt
    fast_period: PositiveInt
    slow_period: PositiveInt
    slope_bars: PositiveInt
    band_pct: NonNegativeFloat
    band_mode: str
    allow_long: bool
    allow_short: bool
    take_profit_pct: PositiveFloat
    stop_out_equity_pct: NonNegativeFloat
    baseline_equity: NonNegativeFloat
    lock_direction: bool
    time_limit_hours: NonNegativeInt
    entry_post_only_seconds: NonNegativeInt
    take_profit_limit: bool
    warmup_days: PositiveInt
    minimum_account_balance: NonNegativeFloat = 100.0


class Cheetah(EntryMixin, RiskMixin, Strategy):
    def __init__(self, config: CheetahConfig) -> None:
        super().__init__(config)
        if config.signal not in SIGNALS:
            raise ValueError(f"signal must be one of {SIGNALS}")
        if config.band_mode not in BAND_MODES:
            raise ValueError(f"band_mode must be one of {BAND_MODES}")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.stop_out_equity_pct >= 100.0:
            raise ValueError("stop_out_equity_pct must be below 100")
        for name in ("initial_capital", "leverage", "order_fraction", "max_total_exposure_fraction", "max_equivalent_leverage", "take_profit_pct"):
            value = getattr(config, name)
            if value is None or not isfinite(float(value)) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("band_pct", "stop_out_equity_pct", "baseline_equity", "minimum_account_balance"):
            if not isfinite(float(getattr(config, name))) or getattr(config, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if config.initial_capital < config.minimum_account_balance:
            raise ValueError("initial_capital is below minimum_account_balance")
        if config.bar_type.instrument_id != config.instrument_id:
            raise ValueError("bar_type must refer to instrument_id")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta == requested.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type: BarType | None = None
        else:
            self.signal_bar_type = requested
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )
        self.fast = ExponentialMovingAverage(config.fast_period)
        self.slow = ExponentialMovingAverage(config.slow_period)
        self._closes: deque[float] = deque(maxlen=config.lookback + 1)
        self._slow_values: deque[float] = deque(maxlen=config.slope_bars + 1)
        self._reset_state()

    def _reset_state(self) -> None:
        self._started = False
        self._closing = False
        self._signal_bars = 0
        self._regime = 0
        self._history_loaded = False
        self._decided = False
        self._halted = False
        self._baseline: float | None = None
        self._target_equity: float | None = None
        self._live_price: float | None = None
        self._last_target_check_ns = 0
        self._entered = False
        self._entry_side = 0
        self._entry_target = None
        self._entry_orders: set = set()
        self._seen_fills: set = set()
        self._entry_filled = Decimal(0)
        self._entry_order_id = None
        self._entry_posts = 0
        self._entry_fees = 0.0
        self._entry_complete = False
        self._entry_deadline_passed = False
        self._pre_entry_equity: float | None = None
        self._exit_basis: tuple[int, float, float, float, float] | None = None
        self._tp_order_id = None
        self._tp_price: float | None = None
        self._exit_orders: dict = {}
        self._exit_reason: str | None = None
        self._warned: set[str] = set()


    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        if (self.instrument.is_inverse or str(self.instrument.quote_currency) != "USDT"
                or str(self.instrument.get_settlement_currency()) != "USDT"):
            self.log.error("Cheetah requires a linear USDT-settled instrument")
            self.stop()
            return
        if self.cache.positions_open() or self.cache.orders_open() or self.cache.orders_inflight():
            self.log.error("Start requires an exclusive flat NETTING account with no pending orders")
            self.stop()
            return
        self._started = True
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start, callback=self._on_history_loaded)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars(
                [self.composite_bar_type], start=start, callback=self._on_history_loaded,
            )
            self.subscribe_bars(self.composite_bar_type)
            self.subscribe_bars(self.config.bar_type)
        self.subscribe_quote_ticks(self.config.instrument_id)
        limit = f"{self.config.time_limit_hours}h" if self.config.time_limit_hours else "none"
        stop = f"{self.config.stop_out_equity_pct:g}% of baseline" if self.config.stop_out_equity_pct else "none"
        self.log.info(
            f"Cheetah {self.config.signal} on {self.signal_bar_type}: leverage {self.config.leverage:g}x, "
            f"order fraction {self.config.order_fraction:g}, take profit +{self.config.take_profit_pct:g}%, "
            f"stop-out {stop}, time limit {limit}, lock direction {self.config.lock_direction}",
        )

    def on_stop(self) -> None:
        self._halted = True
        if not self._started:
            return
        self._cancel_timers()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_quote_ticks(self.config.instrument_id)
        if self.composite_bar_type is None:
            self.unsubscribe_bars(self.signal_bar_type)
        else:
            self.unsubscribe_bars(self.composite_bar_type)
            self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self._closes.clear()
        self._slow_values.clear()
        self._reset_state()


    def _is_signal_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.signal_bar_type:
            return True
        return self.composite_bar_type is not None and bar.bar_type == self.composite_bar_type

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and self._is_signal_bar(data):
            self._update_signal(data.close.as_double())

    def _on_history_loaded(self, request_id) -> None:
        self._history_loaded = True
        self.log.info(f"History loaded: {self._signal_bars} signal bars, regime {self._regime:+d}")
        self._try_start_decision()

    def on_quote_tick(self, tick: QuoteTick) -> None:
        if tick.instrument_id != self.config.instrument_id:
            return
        if not self._decided:
            self._try_start_decision()
            return
        self._check_equity(force=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type and not self._is_signal_bar(bar):
            return
        price = bar.close.as_double()
        if bar.bar_type == self.config.bar_type or self._is_signal_bar(bar):
            self._live_price = price
        signal = self._is_signal_bar(bar)
        if signal:
            self._update_signal(price)
        if not self._decided:
            self._try_start_decision()
            return
        if self._check_equity(force=True):
            return
        if signal:
            self._act()


    def _update_signal(self, close: float) -> None:
        self._signal_bars += 1
        self._closes.append(close)
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        self._slow_values.append(self.slow.value)
        self._regime = self._next_regime(close)

    def _next_regime(self, close: float) -> int:
        cfg = self.config
        if cfg.signal == "trend":
            if self._signal_bars <= cfg.slow_period + cfg.slope_bars:
                return 0
            slope = self._slow_values[-1] - self._slow_values[0]
            if close > self.slow.value and slope > 0:
                return 1
            if close < self.slow.value and slope < 0:
                return -1
            return self._regime if cfg.band_mode == "hold" else 0
        if cfg.signal == "momentum":
            if len(self._closes) <= cfg.lookback or self._closes[0] <= 0:
                return 0
            score = self._closes[-1] / self._closes[0] - 1.0
        else:
            if self._signal_bars <= cfg.slow_period or self.slow.value <= 0:
                return 0
            score = self.fast.value / self.slow.value - 1.0
        band = cfg.band_pct / 100.0
        if score > band:
            return 1
        if score < -band:
            return -1
        return self._regime if cfg.band_mode == "hold" else 0

    def _target_side(self) -> int:
        if self._regime > 0 and not self.config.allow_long:
            return 0
        if self._regime < 0 and not self.config.allow_short:
            return 0
        return self._regime


    def _try_start_decision(self) -> None:
        # Backtests may stream bars without completing historical requests.
        required_bars = {
            "momentum": self.config.lookback + 1,
            "ema": self.config.slow_period + 1,
            "trend": self.config.slow_period + self.config.slope_bars + 1,
        }[self.config.signal]
        if self._decided or self._signal_bars < required_bars or self.instrument is None:
            return
        price = self._mark_price()
        if price is None:
            return
        equity = self._equity(price)
        if equity is None or equity <= 0:
            self._warn_once("equity", "Account equity is unavailable; waiting before the start decision")
            return
        self._decided = True
        self._baseline = float(self.config.baseline_equity) if self.config.baseline_equity > 0 else equity
        self._target_equity = self._baseline * (1.0 + self.config.take_profit_pct / 100.0)
        self.log.info(
            f"Start decision: regime {self._regime:+d}, price {price:g}, equity {equity:.2f}, "
            f"baseline {self._baseline:.2f}, take profit at {self._target_equity:.2f}",
        )
        if self._check_equity(force=True):
            return
        self._act()

    def _act(self) -> None:
        if self._halted or self._closing or self.instrument is None or self._has_pending_entry():
            return
        if self.config.lock_direction and self._entered:
            return
        target = self._target_side()
        own = self._own_quantity()
        side = 0 if own == 0 else (1 if own > 0 else -1)
        if side == target:
            return
        if side != 0:
            self.log.info(f"Regime {target:+d}: closing the {side:+d} position first")
            self._closing = True
            self._cancel_exit_orders()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if target == 0:
            return
        if self._external_quantity() != 0:
            self._warn_once(
                "external",
                "The account already holds a position in this instrument that this run did not open; "
                "close it on the exchange before Cheetah can trade",
            )
            return
        price = self._mark_price()
        if price is not None:
            self._open(target, price)


    def _mark_price(self) -> float | None:
        quote = self.cache.quote_tick(self.config.instrument_id)
        if quote is not None:
            bid, ask = quote.bid_price.as_double(), quote.ask_price.as_double()
            if bid > 0 and ask > 0:
                return (bid + ask) / 2.0
        return self._live_price

    def _equity(self, price: float | None) -> float | None:
        if price is None:
            return None
        try:
            equity = account_equity(self.portfolio, currency=self.instrument.get_settlement_currency(), venue=self.config.instrument_id.venue)
        except (AttributeError, TypeError, ValueError, ArithmeticError):
            self._warn_once("snapshot", "Account equity unavailable")
            return None
        return equity

    def _own_quantity(self) -> float:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return sum(position.signed_qty for position in positions)

    def _external_quantity(self) -> float:
        total = self.portfolio.net_position(self.config.instrument_id)
        own = Decimal(str(self._own_quantity()))
        return float(Decimal(str(total)) - own)

    def _position_quantity(self):
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return positions[0].quantity if positions else None


    def _passive_price(self, direction: int):
        assert self.instrument is not None
        quote = self.cache.quote_tick(self.config.instrument_id)
        if quote is not None and quote.bid_price.as_double() > 0 and quote.ask_price.as_double() > 0:
            return quote.bid_price if direction > 0 else quote.ask_price
        if self._live_price is None:
            return None
        tick = float(self.instrument.price_increment)
        return self.instrument.make_price(self._live_price - tick if direction > 0 else self._live_price + tick)


    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            self.log.warning(message)
