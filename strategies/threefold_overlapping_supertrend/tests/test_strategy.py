from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.threefold_overlapping_supertrend.strategy import PineSupertrend
from strategies.threefold_overlapping_supertrend.strategy import ThreefoldOverlappingSupertrendStrategy
from strategies.threefold_overlapping_supertrend.strategy import ThreefoldOverlappingSupertrendStrategyConfig
from strategies.threefold_overlapping_supertrend.strategy import source_exit_flags
from strategies.threefold_overlapping_supertrend.strategy import source_signal


class ThreefoldOverlappingSupertrendRulesTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = ThreefoldOverlappingSupertrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            atr_period_1=10,
            factor_1=3.0,
            atr_period_2=14,
            factor_2=2.0,
            atr_period_3=20,
            factor_3=2.5,
        )
        self.assertEqual((config.atr_period_1, config.factor_1), (10, 3.0))
        self.assertEqual((config.atr_period_2, config.factor_2), (14, 2.0))
        self.assertEqual((config.atr_period_3, config.factor_3), (20, 2.5))
        self.assertEqual(config.leverage, 10.0)

    def test_entry_requires_all_lines_and_primary_crossover(self) -> None:
        previous = (100.0, 98.0, 97.0)
        self.assertEqual(source_signal(104.0, 99.0, (101.0, 102.0, 103.0), previous), "LONG")
        self.assertIsNone(source_signal(104.0, 101.0, (101.0, 102.0, 103.0), previous))
        self.assertEqual(source_signal(96.0, 101.0, (99.0, 98.0, 97.0), previous), "SHORT")
        self.assertIsNone(source_signal(98.5, 101.0, (99.0, 98.0, 97.0), previous))

    def test_exit_rules_use_previous_lines(self) -> None:
        self.assertEqual(source_exit_flags(99.0, (100.0, 98.0, 97.0)), (True, True))
        self.assertEqual(source_exit_flags(101.0, (100.0, 98.0, 97.0)), (False, True))
        self.assertEqual(source_exit_flags(96.0, (100.0, 98.0, 97.0)), (True, False))

    def test_supertrend_returns_a_line_after_warmup(self) -> None:
        indicator = PineSupertrend(factor=0.1, atr_period=1)
        first = indicator.update(11.0, 9.0, 10.0)
        second = indicator.update(14.0, 12.0, 13.0)
        self.assertEqual(first, 10.2)
        self.assertEqual(second, 12.6)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = ThreefoldOverlappingSupertrendStrategyConfig(**strategy)
        self.assertEqual(str(config.instrument_id), strategy["instrument_id"])
        self.assertEqual(str(config.bar_type), strategy["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, max(config.atr_period_1, config.atr_period_2, config.atr_period_3))
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])

    def test_package_exports_exact_strategy_classes(self) -> None:
        import strategies.threefold_overlapping_supertrend as package

        self.assertEqual(
            package.__all__,
            ["ThreefoldOverlappingSupertrendStrategy", "ThreefoldOverlappingSupertrendStrategyConfig"],
        )
        self.assertTrue(issubclass(ThreefoldOverlappingSupertrendStrategy, object))

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("threefold_overlapping_supertrend", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIsNotNone(descriptor)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.threefold_overlapping_supertrend import strategy as _module
from strategies.threefold_overlapping_supertrend.strategy import ThreefoldOverlappingSupertrendStrategy as _Strategy
from strategies.threefold_overlapping_supertrend.strategy import ThreefoldOverlappingSupertrendStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "threefold-overlapping-supertrend"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy fixed quantity 1 -> 1 x median HYPEUSDT daily close 61.133 (2026-05-22..2026-08-20).
    c = strategy.config
    assert c.initial_capital * c.leverage * c.order_fraction == pytest.approx(61.133)
    assert "quantity" not in preset["strategy"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour ----------------------------------------------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(close + 1), low=f(close - 1), close=f(close), ts_event=10**18)


def _stub(*, long=False, short=False, pending=False):
    calls = []
    live = {"long": long, "short": short, "pending": pending}
    line = _NS(update=lambda h, l, c: 90.0)
    stub = _NS(
        signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR, trade_start_ns=1),
        supertrends=(line, line, line), previous_close=80.0, previous_lines=(95.0, 95.0, 95.0),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        _has_pending_orders=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda signal, price: calls.append(("enter", signal, price)) or True,
    )
    stub._process_bar = _MethodType(_Strategy._process_bar, stub)
    return stub, calls, live


def test_flat_signal_enters_with_managed_size_path():
    stub, calls, _ = _stub()
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", "LONG", 100.0)]


def test_open_position_is_closed_reduce_only_without_entry():
    for side in ("long", "short"):
        stub, calls, _ = _stub(**{side: True})
        _Strategy.on_bar(stub, _mbar())
        assert calls == [("close", True)]


def test_pending_order_blocks_entry_and_close():
    stub, calls, _ = _stub(pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


def test_enter_skips_submission_when_sizing_rejects():
    submitted = []
    stub = _NS(_qty=lambda price: None, submit_order=submitted.append)
    assert _Strategy._enter(stub, "LONG", 100.0) is False and submitted == []


if __name__ == "__main__":
    unittest.main()
