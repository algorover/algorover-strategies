from __future__ import annotations

import math
from collections import deque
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def wma(values: deque[float]) -> float:
    total = 0.0
    weight = 0.0
    for i, value in enumerate(values, start=1):
        total += value * i
        weight += i
    return total / weight if weight > 0.0 else 0.0


def spearman_signal(prices: list[float]) -> tuple[float, int]:
    length = len(prices)
    ranks = list(range(1, length + 1))
    indexed = list(enumerate(prices, start=1))
    for i in range(length):
        for j in range(i + 1, length):
            if indexed[j][1] < indexed[i][1]:
                indexed[i], indexed[j] = indexed[j], indexed[i]
    sorted_prices = [item[1] for item in indexed]
    rank_values = [0] * (length + 1)
    i = 0
    while i < length:
        j = i
        while j + 1 < length and sorted_prices[j + 1] == sorted_prices[i]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            rank_values[indexed[k][0]] = avg_rank
        i = j + 1
    total = 0.0
    for i in range(1, length + 1):
        total += (i - rank_values[i]) ** 2
    denom = length * (length * length - 1)
    signal = 2.0 * (0.5 - (1.0 - ((6.0 * total) / denom))) if denom else 0.0
    prev_signal = 0.0
    return signal, 0


STRATEGY_SLUG = "ehlers-elegant-decycler-combo-flip"


class EhlersElegantDecyclerComboFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    rms_length: PositiveInt = 50
    exit_shift: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EhlersElegantDecyclerComboFlip(Strategy):
    """Ehlers elegant/decycler/instantaneous/spearman combo entries and IT exits.

    FMZ index 3677 (Quantitative-Oscillation-Indicator-Combination-Strategy.md).
    Pine ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``. Long when EO signal, decycler signal,
    price/decycler, rising IT, and spearman all align; short symmetric. Exits use
    ``crossunder(src[100], ITrend)`` / ``crossover(src[100], ITrend)`` with configurable
    ``exit_shift``. Managed ``order_fraction`` replaces Pine sizing.
    Review 2026-08-17: spearman window ordered newest-first to match Pine ``src[i-1]``.

    Managed runtime contract: one netting position. Openings go only through the
    shared capital-fraction decision with the Runtime exposure snapshot. An entry
    while a position is open (opposite signal, or a same-bar IT exit followed by an
    entry) closes reduce-only first and opens only in ``on_position_closed`` once
    flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar breaches the percentage from
    the actual average entry, then latches (cancel orders, keep closing) until flat
    with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EhlersElegantDecyclerComboFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.length)
        rms_len = int(config.rms_length)
        self._src_history: deque[float] = deque(maxlen=max(length + 3, int(config.exit_shift) + 2))
        self._deriv_sq: deque[float] = deque(maxlen=rms_len)
        self._ss_history: deque[float] = deque(maxlen=3)
        self._ss_window: deque[float] = deque(maxlen=length)
        self._it_history: deque[float] = deque(maxlen=3)
        self._price_window: deque[float] = deque(maxlen=length)
        self._prev_signal_val = 0.0
        self._prev_spearman_slope = 0.0
        self._prev_sig = 0
        self._prev_decycler_sig = 0
        self._dec = 0.0
        self._bar_index = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

        a1 = math.exp(-1.414 * math.pi / length)
        b1 = 2.0 * a1 * math.cos(1.414 * math.pi / length)
        self._c1 = 1.0 - b1 + a1 * a1
        self._c2 = b1
        self._c3 = -a1 * a1

        pi = 2.0 * math.asin(1.0)
        two_pi_prd = 2.0 * pi / length
        self._dec_alpha = (math.cos(two_pi_prd) + math.sin(two_pi_prd) - 1.0) / math.cos(two_pi_prd)
        self._it_alpha = 2.0 / (length + 1.0) / 2.0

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
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return

        close = bar.close.as_double()
        closing = (is_long and state["exit_long"]) or (is_short and state["exit_short"])
        if closing:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        holding_long = is_long and not closing
        holding_short = is_short and not closing
        if state["enter_long"] and not holding_long:
            side = OrderSide.BUY
        elif state["enter_short"] and not holding_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close first; open only once actually flat with nothing pending.
            self._deferred_entry = (side, close)
            if not closing:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        src = bar.close.as_double()
        self._bar_index += 1
        src_list = list(self._src_history)
        prev_src2 = src_list[-2] if len(src_list) >= 2 else src
        self._src_history.append(src)

        deriv = src - prev_src2
        self._deriv_sq.append(deriv * deriv)
        rms_len = int(self.config.rms_length)
        if len(self._deriv_sq) < rms_len:
            return None
        rms = sum(self._deriv_sq) / len(self._deriv_sq)
        rms = math.sqrt(rms) if rms > 0.0 else 0.0
        n_deriv = deriv / rms if rms > 0.0 else 0.0
        if n_deriv != 0.0:
            exp_term = math.exp(2.0 * n_deriv)
            i_fish = (exp_term - 1.0) / (exp_term + 1.0)
        else:
            i_fish = 0.0

        prev_ss1 = self._ss_history[-1] if self._ss_history else 0.0
        prev_ss2 = self._ss_history[-2] if len(self._ss_history) >= 2 else 0.0
        if self._bar_index < 3:
            ss = 0.0
        else:
            ss = self._c1 * ((i_fish + prev_ss1) / 2.0) + self._c2 * prev_ss1 + self._c3 * prev_ss2
        self._ss_history.append(ss)

        self._ss_window.append(ss)
        length = int(self.config.length)
        if len(self._ss_window) < length:
            return None
        ss_sig = wma(self._ss_window)
        slo = ss - ss_sig
        prev_slo = self._ss_window[-2] - wma(deque(list(self._ss_window)[:-1], maxlen=length - 1)) if len(self._ss_window) > 1 else slo
        if slo > 0.0:
            sig = 2 if slo > prev_slo else 1
        elif slo < 0.0:
            sig = -2 if slo < prev_slo else -1
        else:
            sig = 0

        prev_dec = self._dec
        prev_src = src_list[-1] if src_list else src
        self._dec = (self._dec_alpha / 2.0) * (src + prev_src) + (1.0 - self._dec_alpha) * prev_dec
        if src > self._dec:
            decycler_sig = 1
        elif src < self._dec:
            decycler_sig = -1
        else:
            decycler_sig = 0

        prev_it2 = self._it_history[-2] if len(self._it_history) >= 2 else src
        prev_it1 = self._it_history[-1] if self._it_history else src
        if self._bar_index < 7:
            itrend = (src + 2.0 * prev_src + prev_src2) / 4.0
        else:
            alpha = self._it_alpha
            itrend = (
                (alpha - alpha * alpha / 4.0) * src
                + 0.5 * alpha * alpha * prev_src
                - (alpha - 0.75 * alpha * alpha) * prev_src2
                + 2.0 * (1.0 - alpha) * prev_it1
                - (1.0 - alpha) * (1.0 - alpha) * prev_it2
            )
        self._it_history.append(itrend)
        prev_it = prev_it1

        self._price_window.append(src)
        if len(self._price_window) < length:
            return None
        prices = list(reversed(self._price_window))
        signal, _ = spearman_signal(prices)
        spearman_slope = signal - self._prev_signal_val
        self._prev_signal_val = signal
        if spearman_slope > 0.0 or signal > 0.0:
            spearman_sig = 2 if spearman_slope > self._prev_spearman_slope else 1
        elif spearman_slope < 0.0 or signal < 0.0:
            spearman_sig = -2 if spearman_slope < self._prev_spearman_slope else -1
        else:
            spearman_sig = 0
        self._prev_spearman_slope = spearman_slope

        prev_sig = self._prev_sig
        prev_decycler_sig = self._prev_decycler_sig
        prev_src_for_cross = src_list[-1] if src_list else src
        prev_dec_for_cross = prev_dec

        enter_long = (
            crossed_over(float(prev_sig), 0.0, float(sig), 0.0)
            and crossed_over(float(prev_decycler_sig), 0.0, float(decycler_sig), 0.0)
            and crossed_over(prev_src_for_cross, prev_dec_for_cross, src, self._dec)
            and src > itrend
            and prev_it < itrend
            and spearman_sig > 0
        )
        enter_short = (
            crossed_under(float(prev_sig), 0.0, float(sig), 0.0)
            and crossed_under(float(prev_decycler_sig), 0.0, float(decycler_sig), 0.0)
            and crossed_under(prev_src_for_cross, prev_dec_for_cross, src, self._dec)
            and src < itrend
            and prev_it > itrend
            and spearman_sig < 0
        )

        shift = int(self.config.exit_shift)
        src_shifted = src_list[-shift] if len(src_list) >= shift else None
        prev_src_shifted = src_list[-shift - 1] if len(src_list) > shift else None
        exit_long = False
        exit_short = False
        if src_shifted is not None and prev_src_shifted is not None:
            exit_long = crossed_under(prev_src_shifted, prev_it, src_shifted, itrend)
            exit_short = crossed_over(prev_src_shifted, prev_it, src_shifted, itrend)

        self._prev_sig = sig
        self._prev_decycler_sig = decycler_sig
        if not trade:
            return None
        return {
            "enter_long": enter_long,
            "enter_short": enter_short,
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._src_history.clear()
        self._deriv_sq.clear()
        self._ss_history.clear()
        self._ss_window.clear()
        self._it_history.clear()
        self._price_window.clear()
        self._prev_signal_val = 0.0
        self._prev_spearman_slope = 0.0
        self._prev_sig = 0
        self._prev_decycler_sig = 0
        self._dec = 0.0
        self._bar_index = 0
        self._exit_pending = False
        self._deferred_entry = None
