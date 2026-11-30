import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.random_entry_point_strategy import strategy as strategy_module
from strategies.random_entry_point_strategy.strategy import RandomEntryPointStrategy, RandomEntryPointStrategyConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
import strategies.random_entry_point_strategy as strategy_package
from strategies.random_entry_point_strategy import RandomEntryPointStrategy
from strategies.random_entry_point_strategy import RandomEntryPointStrategyConfig


class RandomEntryPointStrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = RandomEntryPointStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            random_integer=6,
            stop_loss_pct=5.0,
            take_profit_pct=15.0,
        )
        strategy = RandomEntryPointStrategy(config)
        self.assertEqual(int(strategy.config.random_integer), 6)
        self.assertEqual(float(strategy.config.stop_loss_pct), 5.0)
        self.assertEqual(float(strategy.config.take_profit_pct), 15.0)

    def test_volume_modulo_selects_only_lower_half(self) -> None:
        self.assertTrue(RandomEntryPointStrategy._entry_signal(12.0, 6))
        self.assertTrue(RandomEntryPointStrategy._entry_signal(14.0, 6))
        self.assertFalse(RandomEntryPointStrategy._entry_signal(15.0, 6))
        self.assertFalse(RandomEntryPointStrategy._entry_signal(17.0, 6))

    def test_exit_thresholds_are_strict(self) -> None:
        self.assertFalse(RandomEntryPointStrategy._exit_signal(-5.0, -5.0, 15.0))
        self.assertTrue(RandomEntryPointStrategy._exit_signal(-5.01, -5.0, 15.0))
        self.assertFalse(RandomEntryPointStrategy._exit_signal(15.0, -5.0, 15.0))
        self.assertTrue(RandomEntryPointStrategy._exit_signal(15.01, -5.0, 15.0))

    def test_profit_percentage_uses_entry_close(self) -> None:
        self.assertAlmostEqual(RandomEntryPointStrategy._profit_pct(115.0, 100.0), 15.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = RandomEntryPointStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            random_integer=strategy_data["random_integer"],
            stop_loss_pct=strategy_data["stop_loss_pct"],
            take_profit_pct=strategy_data["take_profit_pct"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(int(config.random_integer), 0)
        self.assertGreater(float(config.stop_loss_pct), 0.0)
        self.assertGreater(float(config.take_profit_pct), 0.0)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "random_entry_point_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RandomEntryPointStrategy)
        self.assertIs(descriptor.config_cls, RandomEntryPointStrategyConfig)

    def test_package_exports_only_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["RandomEntryPointStrategy", "RandomEntryPointStrategyConfig"],
        )

    def test_marketplace_version_is_assigned_version(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")




# --- Strategy Refactor V3 contract -------------------------------------------------


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = RandomEntryPointStrategy._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return RandomEntryPointStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RandomEntryPointStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.5)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


BAR = BarType.from_str(f"{INSTRUMENT}-1-DAY-LAST-EXTERNAL")


def _market_bar(close, volume=12.0):
    return SimpleNamespace(bar_type=BAR, close=SimpleNamespace(as_double=lambda: close),
                           volume=SimpleNamespace(as_double=lambda: volume))


def _bar_stub(*, long=False, short=False, pending=False, in_deal=False, start=0.0,
              avg_px_open=100.0, positions=None, entered=True):
    calls = []
    held = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0, take_profit_pct=15.0,
                               random_integer=6),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: held if positions is None else positions),
        _exit_pending=False, _in_deal=in_deal, _start_price=start,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)) or entered,
    )
    for name in ("_latch_exit", "_restored_entry"):
        setattr(stub, name, MethodType(getattr(RandomEntryPointStrategy, name), stub))
    for name in ("_entry_signal", "_profit_pct", "_exit_signal"):
        setattr(stub, name, getattr(RandomEntryPointStrategy, name))
    return stub, calls


def test_flat_signal_enters_through_sizing_path():
    stub, calls = _bar_stub()
    RandomEntryPointStrategy.on_bar(stub, _market_bar(100.0, volume=12.0))
    assert calls == [("enter", 100.0)] and stub._in_deal and stub._start_price == 100.0


def test_rejected_entry_keeps_strategy_flat():
    stub, calls = _bar_stub(entered=False)
    RandomEntryPointStrategy.on_bar(stub, _market_bar(100.0, volume=12.0))
    assert stub._in_deal is False


def test_stop_below_threshold_latches_reduce_only_close():
    stub, calls = _bar_stub(long=True, in_deal=True, start=100.0)
    RandomEntryPointStrategy.on_bar(stub, _market_bar(95.01))
    assert calls == []
    RandomEntryPointStrategy.on_bar(stub, _market_bar(94.9))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._in_deal is False


def test_restart_rebuilds_reference_from_avg_px_open():
    stub, calls = _bar_stub(long=True, avg_px_open=200.0)
    RandomEntryPointStrategy.on_bar(stub, _market_bar(195.0))
    assert calls == [] and stub._in_deal and stub._start_price == 200.0
    RandomEntryPointStrategy.on_bar(stub, _market_bar(189.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_position_without_strategy_record_is_closed():
    stub, calls = _bar_stub(long=True, positions=[])
    RandomEntryPointStrategy.on_bar(stub, _market_bar(100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls = _bar_stub(pending=True)
    stub._exit_pending = True
    RandomEntryPointStrategy.on_bar(stub, _market_bar(100.0, volume=12.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    RandomEntryPointStrategy.on_bar(stub, _market_bar(100.0, volume=12.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_open_deal_does_not_add():
    stub, calls = _bar_stub(long=True, in_deal=True, start=100.0)
    RandomEntryPointStrategy.on_bar(stub, _market_bar(101.0, volume=12.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.7},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.0},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RandomEntryPointStrategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
