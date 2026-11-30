from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest
import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.flawless_victory_strategy as package
from strategies.flawless_victory_strategy.strategy import FlawlessVictoryStrategy
from strategies.flawless_victory_strategy.strategy import FlawlessVictoryStrategyConfig
from strategies.flawless_victory_strategy import strategy as strategy_module


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class FlawlessVictoryStrategyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        self.config = instantiate_config_class(FlawlessVictoryStrategyConfig, self.payload["strategy"])
        self.strategy = FlawlessVictoryStrategy(self.config)

    def test_package_exposes_exactly_one_strategy_and_config(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.flawless_victory_strategy")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.flawless_victory_strategy")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [FlawlessVictoryStrategyConfig])
        self.assertEqual(concrete_strategies, [FlawlessVictoryStrategy])

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy(
            "flawless_victory_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, FlawlessVictoryStrategy)
        self.assertIs(descriptor.config_cls, FlawlessVictoryStrategyConfig)

    def test_defaults_preserve_source_inputs_and_bar_semantics(self) -> None:
        self.assertTrue(self.config.version_1_enabled)
        self.assertFalse(self.config.version_2_enabled)
        self.assertFalse(self.config.version_3_enabled)
        self.assertEqual(self.config.rsi_length, 14)
        self.assertEqual(self.config.mfi_length, 14)
        self.assertEqual(self.config.bb_length_v1, 20)
        self.assertEqual(self.config.bb_length_v2, 17)
        self.assertEqual(self.config.bb_multiplier, 1.0)
        self.assertEqual(self.config.v2_stop_loss_pct, 6.604)
        self.assertEqual(self.config.v2_take_profit_pct, 2.328)
        self.assertEqual(self.config.v3_stop_loss_pct, 8.882)
        self.assertEqual(self.config.v3_take_profit_pct, 2.317)
        self.assertEqual(self.config.warmup_days, 2)
        self.assertTrue(str(self.config.bar_type).endswith("15-MINUTE-LAST-EXTERNAL"))

    def test_default_variant_preserves_long_entry_and_exit_guards(self) -> None:
        self.assertEqual(
            self.strategy._signals(90.0, 43.0, 50.0, 110.0, 91.0, 108.0, 92.0),
            (True, False, 0),
        )
        self.assertEqual(
            self.strategy._signals(111.0, 71.0, 50.0, 110.0, 91.0, 108.0, 92.0),
            (False, True, 0),
        )
        self.assertEqual(
            self.strategy._signals(90.0, 42.0, 50.0, 110.0, 91.0, 108.0, 92.0),
            (False, False, 0),
        )

    def test_version_two_uses_its_bands_and_rsi_guards(self) -> None:
        values = dict(self.payload["strategy"])
        values.update(version_1_enabled=False, version_2_enabled=True)
        strategy = FlawlessVictoryStrategy(instantiate_config_class(FlawlessVictoryStrategyConfig, values))

        self.assertEqual(strategy._signals(91.0, 43.0, 50.0, 110.0, 90.0, 109.0, 92.0), (True, False, 2))
        self.assertEqual(strategy._signals(110.0, 77.0, 50.0, 111.0, 90.0, 109.0, 92.0), (False, True, 0))

    def test_version_three_uses_mfi_entry_and_combined_exit_guards(self) -> None:
        values = dict(self.payload["strategy"])
        values.update(version_1_enabled=False, version_3_enabled=True)
        strategy = FlawlessVictoryStrategy(instantiate_config_class(FlawlessVictoryStrategyConfig, values))

        self.assertEqual(strategy._signals(89.0, 50.0, 59.0, 110.0, 90.0, 109.0, 92.0), (True, False, 3))
        self.assertEqual(strategy._signals(111.0, 66.0, 65.0, 110.0, 90.0, 109.0, 92.0), (False, True, 0))

    def test_ratio_rsi_handles_source_zero_branches(self) -> None:
        self.assertEqual(self.strategy._ratio_rsi(5.0, 0.0), 100.0)
        self.assertEqual(self.strategy._ratio_rsi(0.0, 5.0), 0.0)
        self.assertEqual(self.strategy._ratio_rsi(5.0, 5.0), 50.0)

    def test_bollinger_uses_population_standard_deviation(self) -> None:
        self.strategy._closes.extend([1.0, 2.0, 3.0])
        upper, lower = self.strategy._bollinger(3) or (0.0, 0.0)

        self.assertAlmostEqual(upper, 2.816496580927726)
        self.assertAlmostEqual(lower, 1.183503419072274)

    def test_percentage_protection_preserves_source_levels(self) -> None:
        stop, take_profit = self.strategy._risk_prices(100.0, 6.604, 2.328)

        self.assertAlmostEqual(stop, 93.396)
        self.assertAlmostEqual(take_profit, 102.328)

    def test_marketplace_has_semver_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)



# --- Strategy Refactor V3 contract -------------------------------------------------

CLS = FlawlessVictoryStrategy
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"


def _preset() -> dict:
    return json.loads((PACKAGE_ROOT / "configs/default.json").read_text())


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
        result = CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "flawless-victory-strategy"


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
    tree = ast.parse((PACKAGE_ROOT / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _bar_stub(*, long=False, pending=False, signals=(False, False, 0), avg_px_open=100.0,
              open_positions=None, values=(1.0,)):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    bar_type = object()
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=bar_type, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        cache=SimpleNamespace(
            positions_open=lambda **kw: state["positions"],
            orders_open=lambda **kw: [1] if state["pending"] else [],
            orders_inflight=lambda **kw: [],
        ),
        _exit_pending=False,
        _update_indicators=lambda bar: values,
        _signals=lambda *v: signals,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_long=lambda close, version: calls.append(("enter", close, version)),
    )
    for name in ("_stop_hit", "_latch_exit", "_has_pending"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(stub, low, close):
    return SimpleNamespace(bar_type=stub.config.bar_type, low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_buy_signal_enters_through_submit_long():
    stub, calls, _ = _bar_stub(signals=(True, False, 2))
    CLS.on_bar(stub, _market_bar(stub, 99.0, 100.0))
    assert calls == [("enter", 100.0, 2)]


def test_long_position_does_not_add_on_another_variant_signal():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False, 3))
    CLS.on_bar(stub, _market_bar(stub, 99.0, 100.0))
    assert calls == []


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False, 0), avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(stub, 90.1, 95.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(stub, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_with_open_position_rebuilds_stop_from_average_fill():
    # A fresh instance has no bracket state; the stop is derived from avg_px_open even
    # before indicators have warmed up.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0, values=None)
    CLS.on_bar(stub, _market_bar(stub, 181.0, 185.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(stub, 180.0, 185.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_long_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(stub, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signals=(True, False, 0))
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(stub, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _market_bar(stub, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0, 0)


def test_sell_signal_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True, 0))
    CLS.on_bar(stub, _market_bar(stub, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def _config(**overrides):
    return instantiate_config_class(FlawlessVictoryStrategyConfig, {**_preset()["strategy"], **overrides})


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"v2_stop_loss_pct": 0.05},
    {"v3_stop_loss_pct": 150.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"]["venue_variants"].values():
        for v in variant["venues"].values():
            assert v["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct", "v2_stop_loss_pct", "v3_stop_loss_pct"):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
