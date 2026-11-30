from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.the_gunbot_bands_strategy as package
from strategies.the_gunbot_bands_strategy.strategy import GunbotBandsStrategy
from strategies.the_gunbot_bands_strategy.strategy import GunbotBandsStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class GunbotBandsStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.the_gunbot_bands_strategy")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.the_gunbot_bands_strategy")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [GunbotBandsStrategyConfig])
        self.assertEqual(concrete_strategies, [GunbotBandsStrategy])

    def test_explicit_config_preserves_source_defaults(self) -> None:
        config = GunbotBandsStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.length, 15)
        self.assertEqual(config.multiplier, 2.0)
        self.assertEqual((config.low_bb, config.high_bb), (25.0, 25.0))
        self.assertEqual(config.trailing_activation_units, 0.0)
        self.assertEqual(config.trailing_stop_units, 99999.0)
        self.assertEqual(config.take_profit_units, 99999.0)
        self.assertEqual(config.stop_loss_units, 99999.0)
        self.assertEqual(
            (config.pyramiding_less, config.pyramiding_equal, config.pyramiding_greater),
            (0, 1, 100),
        )
        self.assertFalse(config.is_adding)
        self.assertEqual(config.leverage, 1.0)

    def test_discovery_and_recommended_preset_are_consistent(self) -> None:
        descriptor = resolve_strategy(
            "the_gunbot_bands_strategy", strategies_root=PACKAGE_ROOT.parent,
        )
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(GunbotBandsStrategyConfig, payload["strategy"])

        self.assertIs(descriptor.strategy_cls, GunbotBandsStrategy)
        self.assertIs(descriptor.config_cls, GunbotBandsStrategyConfig)
        self.assertGreater(config.warmup_days, 0)
        self.assertTrue(str(config.bar_type).endswith("3-MINUTE-LAST-EXTERNAL"))
        self.assertEqual(payload["backtest"]["markets"][0]["instrument_id"], str(config.instrument_id))
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))
        self.assertFalse(payload["backtest"]["download"])

    def test_adjusted_thresholds_preserve_source_formula(self) -> None:
        lower, upper = GunbotBandsStrategy._adjusted_thresholds(
            basis=100.0,
            lower=80.0,
            upper=120.0,
            low_bb=25.0,
            high_bb=25.0,
        )
        self.assertEqual((lower, upper), (85.0, 115.0))

    def test_default_signal_gate_accepts_first_and_hundredth_consecutive_bar(self) -> None:
        long_run = 0
        short_run = 0
        directions = []
        for _ in range(100):
            long_run, short_run, direction = GunbotBandsStrategy._signal_result(
                long_signal=True,
                short_signal=False,
                long_run=long_run,
                short_run=short_run,
                pyramiding_less=0,
                pyramiding_equal=1,
                pyramiding_greater=100,
            )
            directions.append(direction)
        self.assertEqual(directions[0], 1)
        self.assertTrue(all(direction == 0 for direction in directions[1:99]))
        self.assertEqual(directions[99], 1)

    def test_exit_order_and_signal_suppression_match_source(self) -> None:
        common = {
            "position_direction": 1,
            "high": 110.0,
            "low": 89.0,
            "last_entry_close": 100.0,
            "last_high": 120.0,
            "last_low": None,
            "trailing_activation": 0.0,
            "trailing_stop": 1.0,
            "take_profit": 5.0,
            "stop_loss": 5.0,
            "leverage": 1.0,
        }
        self.assertEqual(
            GunbotBandsStrategy._exit_reason(signal_direction=0, **common),
            "take_profit",
        )
        self.assertIsNone(GunbotBandsStrategy._exit_reason(signal_direction=1, **common))

    def test_marketplace_declares_a_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))
        self.assertTrue(marketplace["version"])

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.the_gunbot_bands_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
Cls = strategy_module.GunbotBandsStrategy
CfgCls = strategy_module.GunbotBandsStrategyConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=10.0))
    _event(capsys)
    capital = _preset()["strategy"]["initial_capital"]
    assert float(one) == pytest.approx(capital * 1.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(capital * 2.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert float(two) > float(one)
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
    return CfgCls(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert 0 < strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


@pytest.mark.parametrize("overrides", [
    {"is_adding": True}, {"max_total_exposure_fraction": 0.07}, {"max_total_exposure_fraction": 1.2},
    {"stop_loss_units": 0.5}, {"trailing_stop_units": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_fixed_quantity_mapped_at_median_price():
    cfg = _config()
    # 1.0 SOL x 75.065 median SOLUSDT daily close (2026-05-22..2026-08-19) on 100000 at leverage 1.
    assert cfg.initial_capital * cfg.leverage * cfg.order_fraction == pytest.approx(75.065)
    assert cfg.order_fraction * strategy_module.SOURCE_MAX_PYRAMID_ENTRIES <= cfg.max_total_exposure_fraction
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    for name in ("stop_loss_pct", "stop_loss_units", "trailing_stop_units"):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert manifest["execution_profile"]["shorting_required"] is True


def test_last_allowed_leg_succeeds_and_next_leg_rejected(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, gross=cap - leg) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=cap - leg / 2) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert _size(stub, gross=cap - leg, reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _stub(*, side=0, pending=False, average=100.0, entry_count=0, last_close=100.0):
    calls = []
    state = {"side": side, "pending": pending}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), _exit_pending=False, _deferred_entry=None,
        _entry_count=entry_count, _last_entry_close=last_close,
        _position_direction=lambda: state["side"],
        _average_entry=lambda: average if state["side"] else 0.0,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _open_leg=lambda direction, close: calls.append(("open", direction, close)),
    )
    stub._latch_exit = MethodType(Cls._latch_exit, stub)
    return stub, calls, state


def test_pyramid_add_stops_at_source_maximum():
    stub, calls, _ = _stub(side=1, entry_count=99)
    Cls._submit_entry(stub, 1, 1, 100.0)
    assert calls == [("open", 1, 100.0)]
    stub._entry_count = 100
    Cls._submit_entry(stub, 1, 1, 100.0)
    assert len(calls) == 1


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(side=1, entry_count=5)
    Cls._submit_entry(stub, -1, 1, 101.0)
    assert calls == [("close", INSTRUMENT, True)] and stub._deferred_entry == (-1, 101.0)
    deferred = stub._deferred_entry
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert len(calls) == 1  # still long
    stub._deferred_entry = deferred
    state.update(side=0, pending=True)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert len(calls) == 1  # pending order
    stub._deferred_entry = deferred
    state["pending"] = False
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("open", -1, 101.0)


def _bar(high, low, close=100.0):
    return SimpleNamespace(
        bar_type="BT", open=SimpleNamespace(as_double=lambda: close),
        high=SimpleNamespace(as_double=lambda: high), low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _bar_stub(**kwargs):
    stub, calls, state = _stub(**kwargs)
    stub.config.bar_type = "BT"
    stub.instrument = object()
    stub.bollinger = SimpleNamespace(initialized=True, upper=1000.0, lower=-1000.0)
    stub._update_indicator = lambda close: None
    stub._adjusted_thresholds = Cls._adjusted_thresholds
    stub._signal_result = Cls._signal_result
    stub._exit_reason = Cls._exit_reason
    stub._long_run = stub._short_run = 0
    stub._signal_direction = 0
    stub._last_high = stub._last_low = None
    for name in ("_record_signal", "_update_regime_extreme", "_submit_entry"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def test_stop_loss_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(side=-1, average=100.0)
    Cls.on_bar(stub, _bar(110.0, 99.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(side=0, pending=True)
    Cls.on_bar(stub, _bar(100.0, 100.0))
    assert stub._exit_pending is True
    state["pending"] = False
    Cls.on_bar(stub, _bar(100.0, 100.0))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "open"]


def test_restart_position_without_entry_state_is_closed():
    stub, calls, _ = _bar_stub(side=1, last_close=None)
    Cls.on_bar(stub, _bar(100.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
