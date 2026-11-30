import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_confluence import DualMovingAverageConfluence
from strategies.dual_moving_average_confluence import DualMovingAverageConfluenceConfig
from strategies.dual_moving_average_confluence.strategy import RibbonSignal


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageConfluenceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            anchor_multiplier=0,
            fast_lower_length=5,
            fast_upper_length=25,
            slow_lower_length=28,
            slow_upper_length=72,
            trailing_stop_pct=3.0,
            take_profit_activation_pct=3.0,
            trailing_profit_pct=1.0,
            stop_loss_pct=3.0,
            use_trailing_stop=True,
            use_take_profit=True,
            use_stop_loss=False,
            initial_capital=100000.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.36,
        )
        strategy = DualMovingAverageConfluence(config)
        self.assertEqual(config.anchor_multiplier, 0)
        self.assertEqual(config.fast_lower_length, 5)
        self.assertTrue(config.use_trailing_stop)
        self.assertFalse(config.use_stop_loss)
        self.assertIsInstance(strategy, DualMovingAverageConfluence)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(values.pop("instrument_id"))
        bar_type = BarType.from_str(values.pop("bar_type"))
        config = DualMovingAverageConfluenceConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **values,
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLessEqual(
            config.trailing_profit_pct,
            config.take_profit_activation_pct,
        )
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_upper_length)

    def test_ribbon_signal_requires_two_expanding_bars(self) -> None:
        signal = RibbonSignal(2, 3, 4, 5)
        states = [signal.update(value) for value in (10, 9, 8, 7, 8, 10, 13, 17)]
        first_active = next(index for index, state in enumerate(states) if state)
        self.assertGreaterEqual(first_active, 6)
        self.assertFalse(states[first_active - 1])

    def test_entry_requires_a_new_signal_section(self) -> None:
        config = DualMovingAverageConfluenceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            initial_capital=100000.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.36,
        )
        strategy = DualMovingAverageConfluence(config)

        class SignalSequence:
            def __init__(self) -> None:
                self.values = iter((True, True, False, True))

            def update(self, close: float) -> bool:
                return next(self.values)

        strategy._signal = SignalSequence()
        entries = [strategy._advance_signal(100.0) for _ in range(4)]
        self.assertEqual(entries, [True, False, False, True])

    def test_long_exit_matches_body_based_trailing_rules(self) -> None:
        config = DualMovingAverageConfluenceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            initial_capital=100000.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.36,
        )
        strategy = DualMovingAverageConfluence(config)
        strategy._entry_price = 100.0
        strategy._highest_body = 104.0
        self.assertFalse(strategy._long_exit(103.0))
        self.assertTrue(strategy._long_exit(102.0))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dual_moving_average_confluence import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.DualMovingAverageConfluence
V3_CONFIG = strategy_module.DualMovingAverageConfluenceConfig
SIZING = V3_CLASS._qty
SLUG = "dual-moving-average-confluence"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = SIZING(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    capital = _preset()["strategy"]["initial_capital"]
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    order = cfg.initial_capital * cfg.max_equivalent_leverage
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    # At least one live order, and enough that one more order breaches the cap.
    existing = max(order, cap - order + 1.0)
    if kind == "position":
        kwargs = {"gross": existing}
    elif kind == "reservation":
        kwargs = {"reserved": existing}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5}, {"hard_stop_loss_pct": 0.05}, {"hard_stop_loss_pct": 100.0}, {"anchor_multiplier": 2000}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for block in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in block["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


V3_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _signal_stub(*, long=False, pending=False, entry=False, avg_px_open=100.0, records=True):
    calls = []
    state = {"long": long, "pending": pending, "records": records}

    def positions_open(**kw):
        if not state["long"]:
            return []
        return [SimpleNamespace(avg_px_open=avg_px_open)] if state["records"] else []

    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=V3_BAR,
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, hard_stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=positions_open),
        _exit_pending=False, _entry_price=100.0, _highest_body=100.0,
        _advance_signal=lambda close: entry,
        _has_pending=lambda: state["pending"],
        _long_exit=lambda body_low: False,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    for name in ("_latch_exit", "_stop_hit"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _bar(high, low, close, open_=None):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=V3_BAR,
                           open=SimpleNamespace(as_double=lambda: open_),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_v3_hard_stop_uses_actual_average_entry_and_latches_without_entry():
    stub, calls, state = _signal_stub(long=True, entry=True, avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _bar(101.0, 95.01, 97.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _bar(101.0, 95.0, 97.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["long"] = False
    state["pending"] = True
    V3_CLASS.on_bar(stub, _bar(101.0, 95.0, 97.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    V3_CLASS.on_bar(stub, _bar(101.0, 95.0, 97.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 97.0)


def test_v3_unrecorded_position_closes_and_long_blocks_new_entry():
    stub, calls, _ = _signal_stub(long=True, records=False)
    V3_CLASS.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls
    stub, calls, _ = _signal_stub(long=True, entry=True)
    V3_CLASS.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == []
    stub, calls, _ = _signal_stub(entry=True, pending=True)
    V3_CLASS.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == []


def test_v3_source_trailing_exit_is_reduce_only():
    stub, calls, _ = _signal_stub(long=True)
    stub._long_exit = lambda body_low: True
    stub._flatten = MethodType(V3_CLASS._flatten, stub)
    V3_CLASS.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)] and stub._entry_price == 0.0


if __name__ == "__main__":
    unittest.main()
