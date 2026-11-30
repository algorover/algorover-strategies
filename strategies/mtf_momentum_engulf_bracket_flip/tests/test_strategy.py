import unittest
from math import nextafter

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.mtf_momentum_engulf_bracket_flip import (
    MtfMomentumEngulfBracketFlip,
    MtfMomentumEngulfBracketFlipConfig,
)
from strategies.mtf_momentum_engulf_bracket_flip.strategy import _TrendTracker


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int, volume: str = "200.0000") -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(volume),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.tf_bar_types = [
            BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        ]
        self.config = MtfMomentumEngulfBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            fast_ema_length=3,
            slow_ema_length=5,
            rsi_length=3,
            cmi_period=5,
            volume_ma_length=5,
            vwma_length=5,
        )
        self.strategy = MtfMomentumEngulfBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.tp_multiplier, 2.0)

    def test_real_rsi_supports_both_timeframe_trends(self) -> None:
        # 五周期共用同一趋势类；上涨和下跌都必须通过对应 RSI 过滤。
        for prices, expected in ((range(100, 250), 1), (range(400, 250, -1), -1)):
            tracker = _TrendTracker(9, 21, 14)
            for close in prices:
                tracker.update(float(close))
            self.assertTrue(tracker.ready)
            self.assertEqual(tracker.trend, expected)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(60):
            close += 500.0 if index % 2 else -250.0
            for tf_bar_type in self.tf_bar_types:
                tf_bar = _bar(tf_bar_type, close + 100.0, close - 100.0, close, index)
                self.strategy._trends[
                    next(k for k, v in self.strategy._tf_bar_types.items() if v == tf_bar_type)
                ].update(close)
            bar = _bar(
                self.bar_type,
                high=close + 600.0,
                low=close - 600.0,
                close=close,
                ts=index,
                volume="500.0000",
            )
            self.strategy._advance_signal(bar, trade=False)

    def test_historical_signal_bars_warm_entry_state(self) -> None:
        needed = max(
            int(self.config.slow_ema_length),
            int(self.config.rsi_length),
            int(self.config.volume_ma_length),
            int(self.config.vwma_length),
            int(self.config.cmi_period) + 1,
        )
        close = 50000.0
        for index in range(needed):
            close += 10.0
            for bar_type in self.strategy._tf_bar_types.values():
                if bar_type == self.strategy.signal_bar_type:
                    continue
                self.strategy.on_historical_data(
                    _bar(bar_type, close + 5.0, close - 5.0, close, index + 1),
                )
        self.assertFalse(self.strategy._rsi.initialized)
        self.assertEqual(len(self.strategy._closes), 0)

        close = 50000.0
        for index in range(needed):
            close += 10.0
            self.strategy.on_historical_data(
                _bar(self.strategy.signal_bar_type, close + 5.0, close - 5.0, close, 10_000 + index),
            )
        self.assertTrue(all(tracker.ready for tracker in self.strategy._trends.values()))
        self.assertTrue(self.strategy._rsi.initialized)
        self.assertTrue(self.strategy._volume_ma.initialized)
        self.assertTrue(self.strategy._vwma.initialized)
        self.assertGreater(len(self.strategy._closes), int(self.config.cmi_period))
        result = self.strategy._advance_signal(
            _bar(self.bar_type, close + 15.0, close - 5.0, close + 10.0, 20_000),
            trade=True,
        )
        self.assertEqual(set(result), {"long", "short"})

    def test_live_signal_bar_updates_one_hour_fast_ema(self) -> None:
        class _Portfolio:
            def is_net_long(self, _instrument_id) -> bool:
                return False

            def is_net_short(self, _instrument_id) -> bool:
                return False

        class _Cache:
            def orders_open(self, **_kwargs):
                return []

            def orders_inflight(self, **_kwargs):
                return []

            def positions_open(self, **_kwargs):
                return []

        # portfolio and cache are read-only until the engine registers the strategy;
        # a subclass lets the real on_bar run to the end without an engine.
        class _LiveStrategy(MtfMomentumEngulfBracketFlip):
            portfolio = _Portfolio()
            cache = _Cache()

        strategy = _LiveStrategy(self.config)
        strategy.instrument = object()
        bar = _bar(strategy.signal_bar_type, 101.0, 99.0, 100.0, 1)
        fast = strategy._trends["1h"]._fast
        self.assertEqual(fast.count, 0)

        strategy.on_bar(bar)

        routed = MtfMomentumEngulfBracketFlip(self.config)
        routed._route_bar(bar, trade=False)
        self.assertEqual(fast.count, 1)
        self.assertEqual(float(fast.value), float(routed._trends["1h"]._fast.value))
        self.assertEqual(strategy._trends["5m"]._fast.count, 0)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.mtf_momentum_engulf_bracket_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MtfMomentumEngulfBracketFlip
CONFIG_CLS = strategy_module.MtfMomentumEngulfBracketFlipConfig
SIZE_METHOD = "_qty"
SLUG = "mtf-momentum-engulf-bracket-flip"
SIZE_METHOD = "_qty"
LEGACY_NOTIONAL = 0.3
INVALID = [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"sl_multiplier": 0.05}]
STOP_PARAMS = ["sl_multiplier"]
SIGNAL_ATTR = "_advance_signal"
LONG_SIG = {"long": True, "short": False}
SHORT_SIG = {"long": False, "short": True}
NONE_SIG = {"long": False, "short": False}
STOP_CFG = {"sl_multiplier": 1.0, "tp_multiplier": 2.0}
STOP_PCT = None
EXTRA_BOUND = ["_plan_bracket", "_clear_bracket", "_update_timeframe_trend", "_route_bar"]
EXTRA_STUB = {"_stop_price": 0.0, "_take_profit_price": 0.0, "_planned_bracket": (0.0, 0.0)}


def STUB_HOOK(stub, st):
    """Positions opened by the strategy carry bracket state (wide, not hit by test bars)."""
    if st["positions"] and st["long"]:
        stub._stop_price, stub._take_profit_price = 50.0, 150.0
    elif st["positions"] and st["short"]:
        stub._stop_price, stub._take_profit_price = 150.0, 50.0


def _entry_stub(qty=3.0, **state):
    orders = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", **STOP_CFG),
        **{"order_factory": SimpleNamespace(market=lambda **kw: kw),
           "submit_order": orders.append, "_qty": lambda price: qty, **EXTRA_STUB, **state},
    )
    return stub, orders


def test_signal_bar_range_bracket_planned_and_armed_only_for_approved_entry():
    stub, calls, _ = _bar_stub(signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(102.0, 98.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)] and stub._planned_bracket == (96.0, 108.0)
    stub, orders = _entry_stub(_planned_bracket=(104.0, 92.0))
    Strategy._enter(stub, OrderSide.SELL, 100.0)
    assert len(orders) == 1 and (stub._stop_price, stub._take_profit_price) == (104.0, 92.0)
    stub, orders = _entry_stub(qty=None, _planned_bracket=(104.0, 92.0))
    Strategy._enter(stub, OrderSide.SELL, 100.0)
    assert not orders and stub._stop_price == 0.0


def test_close_based_bracket_exit_latches():
    stub, calls, _ = _bar_stub(long=True, signal=NONE_SIG)
    Strategy.on_bar(stub, _market_bar(101.0, 40.0, 60.0))  # low below stop, close above
    assert not calls
    Strategy.on_bar(stub, _market_bar(101.0, 40.0, 50.0))  # close at stop
    assert calls[:2] == [("cancel",), ("close", True)] and stub._stop_price == 0.0


def test_restart_position_without_bracket_state_is_closed_via_latch():
    stub, calls, _ = _bar_stub(short=True, signal=SHORT_SIG, avg_px_open=100.0)
    stub._stop_price = stub._take_profit_price = 0.0
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls[:2] == [("cancel",), ("close", True)] and not _entries(calls)

# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


class _RsiSignalProbe(Strategy):
    """保留真实行情回调与信号计算，只在提交订单的边界记录方向。"""

    portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False)
    cache = SimpleNamespace(positions_open=lambda **_: [])

    def _has_pending(self):
        return False

    def _enter(self, side, price):
        self.entries.append((side, price))


def _rsi_engulf_context(*, long: bool, **overrides):
    """返回已由真实五周期指标预热的策略及放量吞没 K 线。"""
    strategy = _RsiSignalProbe(_config(**overrides))
    strategy.entries = []
    strategy.instrument = object()

    def bar(kind, open_, close, volume, timestamp):
        return Bar(
            bar_type=kind,
            open=Price.from_str(f"{open_:.2f}"),
            high=Price.from_str(f"{max(open_, close) + 1:.2f}"),
            low=Price.from_str(f"{min(open_, close) - 1:.2f}"),
            close=Price.from_str(f"{close:.2f}"),
            volume=Quantity.from_str(f"{volume:.3f}"),
            ts_event=timestamp, ts_init=timestamp,
        )

    for index in range(150):
        close = 100.0 + index if long else 400.0 - index
        # 最后一根历史线与下一根实时线构成真实吞没形态。
        open_ = 250.0 if index == 149 else close
        for kind in strategy._tf_bar_types.values():
            strategy.on_historical_data(bar(kind, open_, close, 10, index + 1))
    assert strategy.entries == []
    assert strategy._all_trends_ready()
    final = bar(strategy.signal_bar_type, 248 if long else 252,
                252 if long else 248, 1000, 151)
    return strategy, final


@pytest.mark.parametrize("long", [True, False])
def test_real_five_timeframe_signal_reaches_entry_from_live_bar(long):
    strategy, final = _rsi_engulf_context(long=long)
    strategy.on_bar(final)
    assert strategy.entries == [(OrderSide.BUY if long else OrderSide.SELL, float(final.close))]


@pytest.mark.parametrize("long, raw_rsi, expected", [
    (True, 0.49, False), (True, 0.50, False), (True, 0.51, True),
    (False, 0.49, True), (False, 0.50, False), (False, 0.51, False),
])
def test_entry_rsi_threshold_is_strict_and_filters_both_sides(long, raw_rsi, expected):
    # 趋势、吞没、放量、CMI 和 VWMA 使用真实状态，仅精确控制入场 RSI 边界。
    strategy, final = _rsi_engulf_context(
        long=long, rsi_long_threshold=50.0, rsi_short_threshold=50.0,
    )
    strategy._rsi = SimpleNamespace(initialized=True, value=raw_rsi, update_raw=lambda _: None)
    signals = strategy._route_bar(final, trade=True)
    assert signals == {"long": long and expected, "short": not long and expected}


@pytest.mark.parametrize("long, raw_rsi, expected", [
    (True, nextafter(0.55, 0.0), False), (True, 0.55, False),
    (True, nextafter(0.55, 1.0), True),
    (False, nextafter(0.45, 0.0), True), (False, 0.45, False),
    (False, nextafter(0.45, 1.0), False),
])
def test_default_entry_thresholds_keep_adjacent_float_boundaries(long, raw_rsi, expected):
    # 使用默认 55/45 及相邻浮点数；不能用四舍五入或容差抹掉真实的严格大小关系。
    strategy, final = _rsi_engulf_context(long=long)
    strategy._rsi = SimpleNamespace(initialized=True, value=raw_rsi, update_raw=lambda _: None)
    strategy.on_bar(final)
    assert strategy.entries == ([(OrderSide.BUY if long else OrderSide.SELL, float(final.close))]
                                if expected else [])


def test_native_rsi_equal_to_default_long_threshold_does_not_enter():
    from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex

    strategy, final = _rsi_engulf_context(long=True, rsi_length=2)
    # 最后一根收盘 252：259→241→252 的真实 RSI 为 0.55，乘百分制会多出舍入误差。
    indicator = RelativeStrengthIndex(2, ma_type=MovingAverageType.WILDER)
    indicator.update_raw(259.0)
    indicator.update_raw(241.0)
    strategy._rsi = indicator
    strategy.on_bar(final)
    assert indicator.value == 0.55
    assert strategy.entries == []


@pytest.mark.parametrize("long", [True, False])
@pytest.mark.parametrize("raw_rsi", [0.49, 0.50, 0.51])
def test_timeframe_rsi_midpoint_filters_both_sides(long, raw_rsi):
    tracker = _TrendTracker(9, 21, 14)
    for close in (range(100, 250) if long else range(400, 250, -1)):
        tracker.update(float(close))
    tracker._rsi = SimpleNamespace(initialized=True, value=raw_rsi, update_raw=lambda _: None)
    tracker.update(260.0 if long else 240.0)
    expected = (1 if raw_rsi > 0.5 else 0) if long else (-1 if raw_rsi < 0.5 else 0)
    assert tracker.trend == expected


@pytest.mark.parametrize("name", ["rsi_long_threshold", "rsi_short_threshold"])
@pytest.mark.parametrize("threshold", [-1.0, 0.0, 100.1, float("inf"), float("nan")])
def test_rsi_threshold_outside_percentage_scale_is_rejected(name, threshold):
    with pytest.raises(ValueError, match=name):
        Strategy(_config(**{name: threshold}))


def test_rsi_thresholds_accept_upper_endpoint():
    Strategy(_config(rsi_long_threshold=100.0, rsi_short_threshold=100.0))


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds





# --- Reversal / loss-exit behaviour (stubbed engine) ---------------------------------
# Requires LONG_SIG / SHORT_SIG / NONE_SIG (values returned by the stubbed signal method
# SIGNAL_ATTR), STOP_CFG (config attributes used by the risk exit) and STOP_PCT.

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = [name for name in ("_stop_hit", "_latch_exit", "_is_flat", "_avg_entry", "_stage")
         if hasattr(Strategy, name)] + EXTRA_BOUND


def _market_bar(high, low, close, open_=None):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=BAR, ts_event=10**19,
                           open=SimpleNamespace(as_double=lambda: open_),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           volume=SimpleNamespace(as_double=lambda: 1.0))


def _bar_stub(*, long=False, short=False, pending=False, signal=NONE_SIG, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    st = {"positions": positions if open_positions is None else open_positions,
          "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", bar_type=BAR, **STOP_CFG),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"],
                                  is_net_short=lambda i: st["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _tf_bar_types={}, _trends={},
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    setattr(stub, SIGNAL_ATTR, lambda *a, **k: signal)
    for key, value in EXTRA_STUB.items():
        setattr(stub, key, value)
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    hook = globals().get("STUB_HOOK")
    if hook is not None:
        hook(stub, st)
    return stub, calls, st


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _closed(stub):
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))


def test_flat_signal_enters_directly():
    stub, calls, _ = _bar_stub(signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    if SHORT_SIG is not None:
        stub, calls, _ = _bar_stub(signal=SHORT_SIG)
        Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
        assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    if SHORT_SIG is None:
        pytest.skip("long-only source has no reversal")
    stub, calls, st = _bar_stub(short=True, signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("close", True)] and stub._deferred_entry == (OrderSide.BUY, 100.0)
    st["positions"], st["short"] = [], False
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    if SHORT_SIG is None:
        pytest.skip("long-only source has no reversal")
    stub, calls, _ = _bar_stub(long=True, signal=SHORT_SIG)
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    _closed(stub)
    assert not _entries(calls)
    stub2, calls2, st2 = _bar_stub(long=True, signal=SHORT_SIG)
    Strategy.on_bar(stub2, _market_bar(100.5, 99.5, 100.0))
    st2["positions"], st2["long"] = [], False
    stub2._has_pending = lambda: True
    _closed(stub2)
    assert not _entries(calls2)


def test_percent_stop_uses_actual_average_entry_and_latches_without_entry():
    if STOP_PCT is None:
        pytest.skip("bracket stop covered by package-specific tests")
    lower = 100.0 * (100.0 - STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, lower + 0.01, lower + 1.0))
    assert ("cancel",) not in calls and ("close", True) not in calls
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, lower, lower + 1.0))  # exact boundary
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    if SHORT_SIG is not None:
        upper = 100.0 * (100.0 + STOP_PCT) / 100.0
        stub, calls, _ = _bar_stub(short=True, signal=SHORT_SIG, avg_px_open=100.0)
        Strategy.on_bar(stub, _market_bar(upper, 100.0, upper - 1.0))
        assert calls == [("cancel",), ("close", True)] and not _entries(calls)


def test_restart_stop_rebuilt_from_average_entry_without_strategy_state():
    if STOP_PCT is None:
        pytest.skip("bracket stop rebuild covered by package-specific tests")
    lower = 200.0 * (100.0 - STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, avg_px_open=200.0)
    Strategy.on_bar(stub, _market_bar(201.0, lower + 0.5, 200.0))
    assert not calls
    Strategy.on_bar(stub, _market_bar(201.0, lower, 200.0))
    assert calls[:2] == [("cancel",), ("close", True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", True) in calls and stub._exit_pending is True and not _entries(calls)


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, _ = _bar_stub(pending=True, signal=LONG_SIG)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False and _entries(calls)[-1][1] == OrderSide.BUY


def test_same_side_signal_does_not_add_exposure_and_pending_blocks_entry():
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
    stub, calls, _ = _bar_stub(pending=True, signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
