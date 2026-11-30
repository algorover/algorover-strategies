import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.double_channel_breakthrough_turtle import (
    DoubleChannelBreakthroughTurtle,
    DoubleChannelBreakthroughTurtleConfig,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


def _source_default_config() -> DoubleChannelBreakthroughTurtleConfig:
    return DoubleChannelBreakthroughTurtleConfig(
        instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        bar_type=BAR_TYPE,
        enable_long=True,
        enable_short=True,
        risk_pct=2.0,
        fast_period=20,
        slow_period=50,
        warmup_days=3,
    )


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        strategy = DoubleChannelBreakthroughTurtle(_source_default_config())
        self.assertTrue(strategy.config.enable_long)
        self.assertTrue(strategy.config.enable_short)
        self.assertEqual(strategy.config.risk_pct, 2.0)
        self.assertEqual(strategy.config.fast_period, 20)
        self.assertEqual(strategy.config.slow_period, 50)

    def test_slow_breakouts_and_fast_midpoint_use_prior_bars(self):
        strategy = DoubleChannelBreakthroughTurtle(_source_default_config())
        for index in range(50):
            result = strategy._advance(
                _bar(100.0, 110.0, 90.0, 100.0, index + 1),
                trade=True,
            )
            self.assertIsNone(result)
        long_result = strategy._advance(_bar(100.0, 111.0, 95.0, 108.0, 51), trade=True)
        self.assertEqual(long_result, (1, 100.0, 110.0, 90.0, 100.0))

        short_strategy = DoubleChannelBreakthroughTurtle(_source_default_config())
        for index in range(50):
            short_strategy._advance(
                _bar(100.0, 110.0, 90.0, 100.0, index + 1),
                trade=True,
            )
        short_result = short_strategy._advance(
            _bar(100.0, 105.0, 89.0, 92.0, 51),
            trade=True,
        )
        self.assertEqual(short_result, (-1, 100.0, 110.0, 90.0, 100.0))

    def test_both_breakouts_follow_level_nearest_open(self):
        direction = DoubleChannelBreakthroughTurtle._breakout_direction(
            108.0,
            112.0,
            88.0,
            110.0,
            90.0,
            enable_long=True,
            enable_short=True,
        )
        self.assertEqual(direction, 1)

    def test_source_risk_formula_is_preserved(self):
        coefficient = DoubleChannelBreakthroughTurtle._risk_coefficient(110.0, 100.0, 2.0)
        self.assertAlmostEqual(coefficient, 0.22)
        self.assertIsNone(DoubleChannelBreakthroughTurtle._risk_coefficient(100.0, 100.0, 2.0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = DoubleChannelBreakthroughTurtleConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            enable_long=values["enable_long"],
            enable_short=values["enable_short"],
            risk_pct=values["risk_pct"],
            fast_period=values["fast_period"],
            slow_period=values["slow_period"],
            warmup_days=values["warmup_days"],
        )
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreater(config.fast_period, 0)
        self.assertGreater(config.slow_period, 0)
        self.assertGreaterEqual(config.warmup_days * 24, max(config.fast_period, config.slow_period))

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "double_channel_breakthrough_turtle", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, DoubleChannelBreakthroughTurtleConfig)
        self.assertIs(descriptor.strategy_cls, DoubleChannelBreakthroughTurtle)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.double_channel_breakthrough_turtle import strategy as v3_module

V3_PACKAGE = _V3Path(__file__).resolve().parents[1]
V3_STRATEGY = v3_module.DoubleChannelBreakthroughTurtle
V3_CONFIG = v3_module.DoubleChannelBreakthroughTurtleConfig
V3_QTY = "_quantity"
V3_PENDING = "_has_pending"
V3_INSTRUMENT = "INSTR-PERP.BINANCE"


def _v3_preset() -> dict:
    return _v3_json.loads((V3_PACKAGE / "configs/default.json").read_text())


def _v3_manifest() -> dict:
    return _v3_json.loads((V3_PACKAGE / "marketplace.json").read_text())


def _v3_sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _v3_size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(v3_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(V3_STRATEGY, V3_QTY)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _v3_event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _v3_size(_v3_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _v3_event(capsys)
    two = _v3_size(_v3_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _v3_event(capsys)
    cfg = _v3_preset()["strategy"]
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _v3_manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _v3_sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _v3_size(stub, **kwargs) is None
    event = _v3_event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((V3_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}
    direct = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
              and isinstance(n.func, _v3_ast.Attribute) and n.func.attr == "submit_order"]
    assert len(direct) == 1  # the single managed _enter path


def _v3_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"long": long, "short": short, "pending": pending,
             "positions": positions if open_positions is None else open_positions}
    cfg = _v3_preset()["strategy"]
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(**{**cfg, "instrument_id": V3_INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    setattr(stub, V3_PENDING, lambda: state["pending"])
    for name in ("_risk_guard", "_stop_hit", "_latch_exit", "_is_flat", "_open_when_flat",
                 "on_position_closed", "_size_multiplier"):
        if hasattr(V3_STRATEGY, name):
            setattr(stub, name, MethodType(getattr(V3_STRATEGY, name), stub))
    return stub, calls, state


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.0},
    {"max_total_exposure_fraction": 1.5},
    {"risk_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_STRATEGY(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = V3_STRATEGY(_v3_config())
    manifest = _v3_manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert profile["shorting_required"] is True


def test_v3_risk_multiplier_is_bounded_by_one_and_shrinks_wide_stops():
    stub, _, _ = _v3_stub()
    stub._risk_coefficient = V3_STRATEGY._risk_coefficient
    # Tight stop: source coefficient 3 / 0.5 = 6x capital, capped at the order budget.
    assert stub._size_multiplier(100.0, 99.5) == 1.0
    # Wide stop: 3 / 10 = 0.3 of capital against a 0.8 budget.
    assert stub._size_multiplier(100.0, 90.0) == pytest.approx(0.3 / 0.8)
    assert stub._size_multiplier(100.0, 100.0) is None


def test_v3_bounded_multiplier_scales_target_notional(capsys):
    stub = _v3_sizing_stub()
    snapshot = SimpleNamespace(current_equity=100000.0, current_gross_exposure=0.0,
                               reserved_open_order_exposure=0.0)
    with patch.object(v3_module, "account_exposure_snapshot", return_value=snapshot):
        quantity = V3_STRATEGY._quantity(stub, 100.0, 0.5)
    assert float(quantity) == pytest.approx(100000.0 * 0.8 * 0.5 / 200.0, abs=0.01)
    assert _v3_event(capsys)["context"]["strategy_size_multiplier"] == 0.5


def _v3_turtle_stub(signal, **kwargs):
    stub, calls, state = _v3_stub(**kwargs)
    stub.signal_bar_type = "BAR"
    stub._advance = lambda bar, trade: signal
    stub._enter = lambda side, close, level, stop: calls.append(("enter", side, close, level, stop))
    return stub, calls, state


def _v3_bar(high, low, close):
    def num(value):
        return SimpleNamespace(as_double=lambda: value)
    return SimpleNamespace(bar_type="BAR", high=num(high), low=num(low), close=num(close))


def test_v3_fast_midpoint_exit_closes_reduce_only_and_latches():
    stub, calls, state = _v3_turtle_stub((1, 100.0, 110.0, 90.0, 105.0), long=True)
    V3_STRATEGY.on_bar(stub, _v3_bar(106.0, 100.0, 101.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    # Still latched while the close is pending: no new breakout entry.
    state.update(long=False, positions=[], pending=True)
    V3_STRATEGY.on_bar(stub, _v3_bar(111.0, 104.0, 110.0))
    assert not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    V3_STRATEGY.on_bar(stub, _v3_bar(111.0, 104.0, 110.0))
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", OrderSide.BUY, 105.0, 110.0, 100.0)


def test_v3_short_fast_midpoint_exit():
    stub, calls, _ = _v3_turtle_stub((0, 100.0, 110.0, 90.0, 95.0), short=True)
    V3_STRATEGY.on_bar(stub, _v3_bar(100.0, 94.0, 99.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_no_pyramiding_while_in_position():
    stub, calls, _ = _v3_turtle_stub((1, 100.0, 110.0, 90.0, 105.0), long=True)
    V3_STRATEGY.on_bar(stub, _v3_bar(112.0, 104.0, 111.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
