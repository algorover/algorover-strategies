import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.obv_pyramid import ObvPyramid, ObvPyramidConfig
from strategies.obv_pyramid.strategy import ObvSignal


def _bar(close: float, ts: int, *, volume: float = 100.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1.0:.2f}"),
        low=Price.from_str(f"{close - 1.0:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = ObvPyramidConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=250,
            slow_length=500,
            obv_length=20,
            take_profit_percent=3.0,
            stop_loss_percent=10.0,
            order_fraction=0.20,
            max_entries=5,
            warmup_days=21,
        )
        strategy = ObvPyramid(config)
        self.assertEqual(strategy.config.fast_length, 250)
        self.assertEqual(strategy.config.max_entries, 5)

    def test_signal_requires_ema_filter_and_zero_crossover(self):
        signal = ObvSignal(fast_length=2, slow_length=3, obv_length=3)
        results = [
            signal.update(100.0, 10.0),
            signal.update(99.0, 10.0),
            signal.update(98.0, 10.0),
            signal.update(101.0, 20.0),
        ]
        self.assertEqual(results, [False, False, False, True])

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = ObvPyramidConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(preset["backtest"]["venues"]["BINANCE"]["oms_type"], "HEDGING")

    def test_strategy_advances_warmup_bars_without_trading(self):
        config = ObvPyramidConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = ObvPyramid(config)
        for index in range(510):
            strategy._advance(_bar(100.0 + index * 0.1, index + 1), trade=False)
        self.assertTrue(strategy._signal.initialized)

    def test_discovery_resolves_package_exports(self):
        descriptor = resolve_strategy("obv_pyramid", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, ObvPyramid)
        self.assertIs(descriptor.config_cls, ObvPyramidConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.obv_pyramid import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Cls = strategy_module.ObvPyramid
CfgCls = strategy_module.ObvPyramidConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert one == pytest.approx(10000.0 * 1.0 * 0.2 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(10000.0 * 2.0 * 0.2 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "obv-pyramid"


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


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.9}, {"max_total_exposure_fraction": 1.2}, {"max_entries": 6}, {"stop_loss_percent": 0.05}, {"stop_loss_percent": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Legacy account-balance allocation_per_entry 0.2 per leg at the original venue leverage 1.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(2000.0)
    assert notional >= 20.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_percent",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, gross=leg * (cfg.max_entries - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * cfg.max_entries) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _obv_stub(positions, *, pending=False, signal=True):
    calls = []
    st = {"pending": pending}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), _exit_levels={}, _closing_positions=set(),
        _signal=SimpleNamespace(update=lambda close, volume: signal),
        _open_positions=lambda: positions,
        _has_pending_orders=lambda: st["pending"],
        close_position=lambda position, reduce_only: calls.append(("close", position.id, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    stub._exit_triggered_positions = MethodType(Cls._exit_triggered_positions, stub)
    return stub, calls, st


def _obar(high, low, close):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           volume=SimpleNamespace(as_double=lambda: 1.0))


def test_entries_stop_at_the_source_leg_limit():
    legs = [SimpleNamespace(id=f"P{i}", avg_px_open=100.0) for i in range(4)]
    stub, calls, _ = _obv_stub(legs)
    Cls._advance(stub, _obar(101.0, 99.0, 100.0), trade=True)
    assert calls == [("enter", 100.0)]
    legs.append(SimpleNamespace(id="P4", avg_px_open=100.0))
    stub, calls, _ = _obv_stub(legs)
    Cls._advance(stub, _obar(101.0, 99.0, 100.0), trade=True)
    assert calls == []


def test_restart_levels_rebuilt_from_avg_px_open_and_stop_close_retried_until_flat():
    leg = SimpleNamespace(id="P0", avg_px_open=100.0)
    stub, calls, st = _obv_stub([leg], signal=False)
    Cls._advance(stub, _obar(101.0, 99.0, 100.0), trade=True)  # restart: levels rebuilt, not yet active
    assert calls == [] and stub._exit_levels["P0"] == pytest.approx((90.0, 103.0))
    Cls._advance(stub, _obar(100.0, 90.0, 95.0), trade=True)
    assert calls == [("close", "P0", True)]
    st["pending"] = True
    Cls._advance(stub, _obar(100.0, 96.0, 97.0), trade=True)
    assert calls == [("close", "P0", True)]  # close in flight: no duplicate
    st["pending"] = False
    Cls._advance(stub, _obar(100.0, 96.0, 97.0), trade=True)
    assert calls == [("close", "P0", True), ("close", "P0", True)]  # latched retry, reduce-only
