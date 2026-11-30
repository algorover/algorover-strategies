from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.dual_momentum_squeeze_smi_ubs as package
from strategies.dual_momentum_squeeze_smi_ubs.strategy import _SignalState
from strategies.dual_momentum_squeeze_smi_ubs.strategy import DualMomentumSqueezeSmiUbsStrategy
from strategies.dual_momentum_squeeze_smi_ubs.strategy import DualMomentumSqueezeSmiUbsStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class DualMomentumSqueezeSmiUbsStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dual_momentum_squeeze_smi_ubs")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dual_momentum_squeeze_smi_ubs")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [DualMomentumSqueezeSmiUbsStrategyConfig])
        self.assertEqual(concrete_strategies, [DualMomentumSqueezeSmiUbsStrategy])

    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = DualMomentumSqueezeSmiUbsStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
            smi_length=20,
            smi_smoothing=5,
            ultimate_length=14,
            stop_loss_pct=2.5,
            take_profit_pct=0.4,
            warmup_days=3,
        )
        self.assertEqual(config.smi_length, 20)
        self.assertEqual(config.smi_smoothing, 5)
        self.assertEqual(config.ultimate_length, 14)
        self.assertEqual(config.stop_loss_pct, 2.5)
        self.assertEqual(config.take_profit_pct, 0.4)

    def test_discovery_and_recommended_preset_are_consistent(self) -> None:
        descriptor = resolve_strategy(
            "dual_momentum_squeeze_smi_ubs", strategies_root=Path(__file__).resolve().parents[2],
        )
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(DualMomentumSqueezeSmiUbsStrategyConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertIs(descriptor.strategy_cls, DualMomentumSqueezeSmiUbsStrategy)
        self.assertIs(descriptor.config_cls, DualMomentumSqueezeSmiUbsStrategyConfig)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        required_bars = config.smi_length + (2 * config.smi_smoothing) - 2
        self.assertGreaterEqual(config.warmup_days * 12, required_bars)
        self.assertFalse(payload["backtest"]["download"])

    def test_short_condition_preserves_strict_source_logic(self) -> None:
        signal = _SignalState.short_condition
        self.assertTrue(signal(2.0, 3.0, 99.0, 100.0, 101.0, 100.0))
        self.assertFalse(signal(3.0, 3.0, 99.0, 100.0, 101.0, 100.0))
        self.assertFalse(signal(2.0, 3.0, 100.0, 100.0, 101.0, 100.0))
        self.assertFalse(signal(2.0, 3.0, 99.0, 100.0, 99.0, 100.0))
        self.assertFalse(signal(None, 3.0, 99.0, 100.0, 101.0, 100.0))

    def test_exit_prices_use_fill_average_and_source_percentages(self) -> None:
        target, stop = DualMomentumSqueezeSmiUbsStrategy.exit_prices(100.0, 0.4, 2.5)
        self.assertAlmostEqual(target, 99.6)
        self.assertAlmostEqual(stop, 102.5)

    def test_signal_warmup_matches_nested_source_averages(self) -> None:
        state = _SignalState(smi_length=3, smi_smoothing=2, ultimate_length=2)
        for close in (1.0, 2.0, 3.0, 4.0):
            self.assertFalse(state.update(close + 1.0, close - 1.0, close))
        self.assertIsNone(state._previous_momentum)
        state.update(6.0, 4.0, 5.0)
        self.assertIsNotNone(state._previous_momentum)

    def test_marketplace_keeps_assigned_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))
        version = tuple(int(part) for part in marketplace["version"].split("."))
        self.assertGreaterEqual(version, (0, 1, 2))

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_momentum_squeeze_smi_ubs import strategy as strategy_module
from strategies.dual_momentum_squeeze_smi_ubs.strategy import DualMomentumSqueezeSmiUbsStrategy, DualMomentumSqueezeSmiUbsStrategyConfig

PACKAGE = Path(__file__).resolve().parents[1]
CLS = DualMomentumSqueezeSmiUbsStrategy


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
        result = CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=20.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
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
    return DualMomentumSqueezeSmiUbsStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.639246)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "BTCUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _bar_stub(*, short=False, pending=False, signal=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if short else []
    holder = {"positions": positions if open_positions is None else open_positions,
              "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=SIGNAL_BAR, stop_loss_pct=2.5),
        portfolio=SimpleNamespace(is_flat=lambda i: not holder["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        _exit_pending=False,
        _update_signal=lambda bar: signal,
        _has_pending=lambda: holder["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_short_entry=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, holder


def _market_bar(high, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           close=SimpleNamespace(as_double=lambda: close))


def test_bar_close_stop_backup_latches_reduce_only_close_until_flat():
    stub, calls, holder = _bar_stub(short=True, signal=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(102.49, 101.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(102.5, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    holder.update(short=False, positions=[], pending=True)
    CLS.on_bar(stub, _market_bar(103.0, 101.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    holder["pending"] = False
    CLS.on_bar(stub, _market_bar(103.0, 101.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 101.0)


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(short=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(100.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_no_entry_while_short_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal=True)
    CLS.on_bar(stub, _market_bar(100.0, 100.0))
    assert calls == []
    stub, calls, _ = _bar_stub(pending=True, signal=True)
    CLS.on_bar(stub, _market_bar(100.0, 100.0))
    assert calls == []


def test_protective_orders_not_attached_during_exit_latch():
    submitted = []
    stub = SimpleNamespace(instrument=object(), config=SimpleNamespace(instrument_id=INSTRUMENT),
                           _exit_pending=True, submit_order=lambda *a, **k: submitted.append(a))
    CLS.on_position_opened(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert submitted == []


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
