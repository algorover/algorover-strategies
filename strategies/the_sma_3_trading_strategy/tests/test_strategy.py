from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.the_sma_3_trading_strategy import TheSMA3TradingStrategy
from strategies.the_sma_3_trading_strategy import TheSMA3TradingStrategyConfig
from strategies.the_sma_3_trading_strategy.strategy import SMA3Signal


class SMA3SignalTest(unittest.TestCase):
    def test_waits_for_complete_source_window(self) -> None:
        signal = SMA3Signal(period=3, offset_percent=10.0)
        self.assertIsNone(signal.update(high=1.0, low=1.0, close=1.0).middle)
        self.assertIsNone(signal.update(high=2.0, low=2.0, close=2.0).middle)
        levels = signal.update(high=3.0, low=3.0, close=3.0)
        self.assertEqual(levels.middle, 2.0)

    def test_source_defaults_produce_fixed_percentage_bands(self) -> None:
        signal = SMA3Signal(period=20, offset_percent=15.0)
        levels = None
        for _ in range(20):
            levels = signal.update(high=100.0, low=100.0, close=100.0)
        assert levels is not None
        self.assertEqual(levels.middle, 100.0)
        self.assertAlmostEqual(levels.upper, 115.0)
        self.assertAlmostEqual(levels.lower, 85.0)

    def test_exit_requires_strict_intrabar_cross_of_middle_sma(self) -> None:
        signal = SMA3Signal(period=2, offset_percent=15.0)
        signal.update(high=100.0, low=100.0, close=100.0)
        crossing = signal.update(high=101.0, low=99.0, close=100.0)
        self.assertTrue(crossing.exit_position)

        touching = SMA3Signal(period=2, offset_percent=15.0)
        touching.update(high=100.0, low=100.0, close=100.0)
        self.assertFalse(touching.update(high=100.0, low=99.0, close=100.0).exit_position)


class ConfigurationTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = TheSMA3TradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertTrue(config.allow_long)
        self.assertFalse(config.allow_short)
        self.assertEqual(config.leverage * config.order_fraction, 1.0)
        self.assertEqual(config.sma_period, 20)
        self.assertEqual(config.offset_percent, 15.0)
        self.assertEqual(config.max_entries, 5)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = TheSMA3TradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            allow_long=strategy["allow_long"],
            allow_short=strategy["allow_short"],
            sma_period=strategy["sma_period"],
            offset_percent=strategy["offset_percent"],
            max_entries=strategy["max_entries"],
            warmup_days=strategy["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.sma_period)
        self.assertTrue(config.allow_long or config.allow_short)

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy(
            "the_sma_3_trading_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, TheSMA3TradingStrategyConfig)
        self.assertIs(descriptor.strategy_cls, TheSMA3TradingStrategy)


class PackageExportTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.the_sma_3_trading_strategy as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [TheSMA3TradingStrategyConfig])
        self.assertEqual(strategies, [TheSMA3TradingStrategy])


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

from strategies.the_sma_3_trading_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
Cls = strategy_module.TheSMA3TradingStrategy
CfgCls = strategy_module.TheSMA3TradingStrategyConfig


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
    {"max_total_exposure_fraction": 0.9}, {"max_entries": 6}, {"allow_short": True},
    {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_both_sides_allowed_with_fitting_fraction():
    assert Cls(_config(allow_short=True, order_fraction=0.1)) is not None


def test_preset_maps_source_equity_percent_at_venue_leverage():
    cfg = _config()
    assert cfg.initial_capital * cfg.leverage * cfg.order_fraction == pytest.approx(100000.0)
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


def test_last_allowed_entry_succeeds_and_next_entry_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = stub.config.initial_capital * stub.config.leverage * stub.config.order_fraction
    legs = stub.config.max_entries
    assert _size(stub, gross=leg * (legs - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * legs) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert _size(stub, gross=leg * (legs - 1), reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_same_bar_second_entry_excludes_and_counts_first(capsys):
    stub = _sizing_stub(allow_short=True, order_fraction=0.1)
    # Use an explicit leverage cap for this ladder-boundary scenario.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    snapshot = SimpleNamespace(current_equity=100000.0, current_gross_exposure=400000.0,
                               reserved_open_order_exposure=0.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        assert Cls._qty(stub, 100.0, (("O-1", 50000.0),)) is not None
        assert Cls._qty(stub, 100.0, (("O-1", 50000.0), ("O-2", 50000.0))) is None
    assert reader.call_args_list[0].kwargs["exclude_order_ids"] == ("O-1",)
    assert reader.call_args_list[1].kwargs["exclude_order_ids"] == ("O-1", "O-2")
    events = [json.loads(line.removeprefix("EDGE_EVENT ")) for line in capsys.readouterr().out.splitlines()
              if line.startswith("EDGE_EVENT ")]
    assert events[0]["context"]["reserved_open_order_exposure"] == 50000.0
    assert events[1]["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_stop_loss_boundaries():
    hit = strategy_module.stop_loss_hit
    assert hit(1, 101.0, 90.0, 100.0, 10.0)
    assert not hit(1, 101.0, 90.01, 100.0, 10.0)
    assert hit(-1, 110.0, 99.0, 100.0, 10.0)
    assert not hit(0, 200.0, 1.0, 100.0, 10.0)


def _bar_stub(*, side=1, pending=False, average=100.0):
    calls = []
    state = {"side": side, "pending": pending}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(),
        _exit_pending=False, _bar_legs=[], entry_counts={"LONG": 3, "SHORT": 0}, entry_order_ids={},
        signal=SimpleNamespace(update=lambda **kw: strategy_module.SMA3Levels(100.0, 115.0, 85.0, False)),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["side"] > 0,
                                  is_net_short=lambda i: state["side"] < 0),
        _average_entry=lambda: average if state["side"] else 0.0,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _refresh_entry=lambda side, price, close: calls.append(("entry", side, price)),
    )
    stub._latch_exit = MethodType(Cls._latch_exit, stub)
    return stub, calls, state


def _stub_bar(high=101.0, low=99.0):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: 100.0))


def test_stop_loss_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub()
    Cls._process_bar(stub, _stub_bar(low=90.01), allow_orders=True)
    assert calls == [("entry", "LONG", 85.0)]
    calls.clear()
    Cls._process_bar(stub, _stub_bar(low=90.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub.entry_counts["LONG"] == 0
    state.update(side=0, pending=True)
    Cls._process_bar(stub, _stub_bar(), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "entry"]
    state["pending"] = False
    Cls._process_bar(stub, _stub_bar(), allow_orders=True)
    assert stub._exit_pending is False and calls[-1] == ("entry", "LONG", 85.0)


def test_restart_position_is_protected_by_stop_from_average_fill():
    stub, calls, _ = _bar_stub(average=200.0)
    stub.entry_counts = {"LONG": 0, "SHORT": 0}
    Cls._process_bar(stub, _stub_bar(high=181.0, low=180.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
