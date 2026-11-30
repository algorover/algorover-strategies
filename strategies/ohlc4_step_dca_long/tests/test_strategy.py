import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ohlc4_step_dca_long import Ohlc4StepDcaLong, Ohlc4StepDcaLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Ohlc4StepDcaLongConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = Ohlc4StepDcaLong(config)
        self.assertEqual(strategy.config.max_safety_orders, 30)

    def test_safety_threshold_geometric(self):
        threshold = __import__(
            "strategies.ohlc4_step_dca_long.strategy",
            fromlist=["safety_threshold"],
        ).safety_threshold(
            initial_price=100.0,
            price_deviation_pct=1.0,
            step_scale=1.1,
            current_so=1,
        )
        self.assertAlmostEqual(threshold, 99.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.ohlc4_step_dca_long import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.Ohlc4StepDcaLong
CfgCls = strategy_module.Ohlc4StepDcaLongConfig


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
    assert one == pytest.approx(100000.0 * 1.0 * 0.001 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.001 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ohlc4-step-dca-long"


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


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.15}, {"max_total_exposure_fraction": 1.2}, {"max_safety_orders": 40}, {"safe_order_volume_scale": 1.5}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.05}])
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
    # Legacy cycle-start-equity initial/safety order fractions 0.001 at the original venue leverage 1.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(100.0)
    assert notional >= 5.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_stop_loss_hit_uses_scaled_boundaries():
    hit = strategy_module.stop_loss_hit
    assert hit(1, 100.0, 101.0, 30.0, 70.0)
    assert not hit(1, 100.0, 101.0, 30.01, 70.0)
    assert hit(1, None, 101.0, 99.0, 70.0)


def test_default_ladder_fits_the_envelope_and_stop_lies_beyond_the_deepest_level():
    cfg = _preset()["strategy"]
    ladder = cfg["order_fraction"] * strategy_module.ladder_multiplier_sum(
        cfg["safe_order_volume_scale"], cfg["max_safety_orders"])
    assert ladder == pytest.approx(0.165494, abs=1e-6) and ladder <= cfg["max_total_exposure_fraction"]
    deepest = strategy_module.safety_threshold(
        initial_price=1.0, price_deviation_pct=cfg["price_deviation_pct"],
        step_scale=cfg["safe_order_step_scale"], current_so=cfg["max_safety_orders"])
    legs = [(1.0, 1.0)]
    for k in range(1, cfg["max_safety_orders"] + 1):
        level = strategy_module.safety_threshold(
            initial_price=1.0, price_deviation_pct=cfg["price_deviation_pct"],
            step_scale=cfg["safe_order_step_scale"], current_so=k)
        avg = sum(m for _, m in legs) / sum(m / px for px, m in legs)
        assert avg * (100.0 - cfg["stop_loss_pct"]) / 100.0 < level  # stop never fires above the next level
        legs.append((level, cfg["safe_order_volume_scale"] ** (k - 1)))
    assert deepest > 0.0


def test_largest_safety_leg_fits_after_the_full_ladder_and_cap_rejects(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    base = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    last = cfg.safe_order_volume_scale ** (cfg.max_safety_orders - 1)
    before_last = base * (strategy_module.ladder_multiplier_sum(cfg.safe_order_volume_scale, cfg.max_safety_orders) - last)
    assert float(_size(stub, last, gross=before_last)) == pytest.approx(base * last / 200.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    assert _size(stub, last, gross=cap - base * last + 1.0) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _dca_stub(*, long=False, pending=False, avg=100.0, so=0, initial=0.0):
    calls = []
    st = {"long": long, "pending": pending, "avg": avg if long else None}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), signal_bar_type="BT", instrument=object(),
        _exit_pending=False, _cycle_active=so > 0, _current_so=so, _initial_price=initial,
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"], is_flat=lambda i: not st["long"]),
        _average_entry_price=lambda: st["avg"],
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_leg=lambda price, multiplier: calls.append(("leg", round(price, 6), round(multiplier, 6))) or True,
    )
    for name in ("_latch_exit", "_stop_required", "_reset_cycle", "_enter_initial", "_enter_safety"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _dbar(o, h, l, c):
    return SimpleNamespace(bar_type="BT", open=SimpleNamespace(as_double=lambda: o),
                           high=SimpleNamespace(as_double=lambda: h),
                           low=SimpleNamespace(as_double=lambda: l),
                           close=SimpleNamespace(as_double=lambda: c))


def test_flat_opens_initial_leg_then_scaled_safety_legs_until_the_source_bound():
    stub, calls, st = _dca_stub()
    Cls.on_bar(stub, _dbar(100.0, 100.0, 100.0, 100.0))
    assert calls == [("leg", 100.0, 1.0)] and stub._current_so == 1
    st.update(long=True, avg=100.0)
    Cls.on_bar(stub, _dbar(99.4, 99.4, 99.4, 99.4))
    assert calls[-1] == ("leg", 99.4, 1.0) and stub._current_so == 2
    stub._current_so = 3
    Cls.on_bar(stub, _dbar(98.0, 98.0, 98.0, 98.0))
    assert calls[-1] == ("leg", 98.0, 1.21)
    stub._current_so = stub.config.max_safety_orders + 1
    count = len(calls)
    Cls.on_bar(stub, _dbar(50.0, 50.0, 50.0, 50.0))
    assert len(calls) == count  # no leg beyond max_safety_orders


def test_stop_touch_latches_reduce_only_exit_until_flat():
    stub, calls, st = _dca_stub(long=True, avg=100.0, so=5, initial=100.0)
    Cls.on_bar(stub, _dbar(31.0, 31.0, 30.0, 30.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._current_so == 0
    st.update(long=False, avg=None, pending=True)
    Cls.on_bar(stub, _dbar(31.0, 31.0, 30.0, 30.5))
    assert stub._exit_pending is True
    st["pending"] = False
    Cls.on_bar(stub, _dbar(31.0, 31.0, 30.0, 30.5))
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "leg"]


def test_restart_position_stop_rebuilt_from_avg_px_open_without_new_legs():
    stub, calls, st = _dca_stub(long=True, avg=200.0, so=0)
    Cls.on_bar(stub, _dbar(100.0, 100.0, 90.0, 95.0))
    assert calls == []  # no cycle anchor: no safety leg; stop 70% below 200 not reached
    Cls.on_bar(stub, _dbar(60.0, 61.0, 60.0, 60.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    st["avg"] = None
    stub._exit_pending = False
    calls.clear()
    Cls.on_bar(stub, _dbar(100.0, 100.0, 99.0, 99.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]  # no average entry: fail closed
