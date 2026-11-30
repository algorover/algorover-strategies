import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ranged_volume_dca_long import RangedVolumeDcaLong, RangedVolumeDcaLongConfig
from strategies.ranged_volume_dca_long.strategy import safety_threshold


def _bar(
    bar_type: BarType,
    close: float,
    ts: int,
    *,
    volume: float = 100.0,
    open_offset: float = -50.0,
) -> Bar:
    open_ = close + open_offset
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{close + 500:.2f}"),
        low=Price.from_str(f"{close - 500:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = RangedVolumeDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            volume_range_length=5,
        )
        self.strategy = RangedVolumeDcaLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.max_safety_orders, 5)

    def test_safety_threshold_matches_pine_shape(self) -> None:
        threshold = safety_threshold(
            initial_price=100.0,
            price_deviation=0.06,
            step_scale=1.4,
            current_so=1,
            max_safe_orders=5,
        )
        self.assertLess(threshold, 100.0)

    def test_volume_signal_numeric_path(self) -> None:
        for index in range(10):
            volume = 100.0 + index
            self.strategy._update_volume(
                _bar(self.bar_type, 50000.0 + index * 10, index, volume=volume),
                track_signal=False,
            )
        signal = self.strategy._update_volume(
            _bar(self.bar_type, 50100.0, 10, volume=500.0, open_offset=-100.0),
            track_signal=True,
        )
        self.assertTrue(signal)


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

from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from strategies.ranged_volume_dca_long import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.RangedVolumeDcaLong
CfgCls = strategy_module.RangedVolumeDcaLongConfig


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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=10.0))
    _event(capsys)
    fraction = _preset()["strategy"]["order_fraction"]
    assert one == pytest.approx(100000.0 * 1.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ranged-volume-dca-long"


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


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.001}, {"max_total_exposure_fraction": 1.2}, {"max_total_exposure_fraction": 0.3}, {"max_safety_orders": 7}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.05}])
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
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(200.0)  # legacy initial_order_fraction 0.002 of 100000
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


def test_discovery_resolves_v3_package():
    descriptor = resolve_strategy("ranged_volume_dca_long", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is Cls
    assert descriptor.config_cls is CfgCls


def test_ladder_invariant_matches_legacy_fractions():
    ladder = strategy_module.ladder_multiplier_sum(5.0, 2.0, 5)
    assert 0.002 * ladder == pytest.approx(0.312)
    legs = [strategy_module.safety_leg_multiplier(5.0, 2.0, k) * 0.002 for k in range(5)]
    assert legs == pytest.approx([0.01, 0.02, 0.04, 0.08, 0.16])  # legacy safety fractions


def test_last_allowed_leg_succeeds_and_next_leg_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    base = 100000.0 * 0.002
    filled = base * (1 + 5 + 10 + 20 + 40)
    assert _size(stub, 80.0, gross=filled) is not None  # fifth (last) safety leg
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, 160.0, gross=filled + base * 80.0) is None  # a sixth leg does not fit
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _sbar(high, low, close, open_=None):
    return SimpleNamespace(
        bar_type="BT",
        high=SimpleNamespace(as_double=lambda: high),
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
        open=SimpleNamespace(as_double=lambda: close if open_ is None else open_),
    )


def _stub(*, long=False, pending=False, positions=None, up=False):
    calls = []
    st = {"flat": not long, "pending": pending, "positions": positions or []}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(), signal_bar_type="BT",
        _exit_pending=False, _cycle_active=False, _initial_price=0.0, _current_so=0,
        _safety_legs=0, _avg_price=0.0,
        portfolio=SimpleNamespace(is_flat=lambda i: st["flat"], is_net_long=lambda i: not st["flat"],
                                  is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _update_volume=lambda bar, track_signal: up,
        _position_qty=lambda: 1.0,
    )
    stub._buy = lambda mult, price: calls.append(("buy", mult, price)) or 1.0
    stub._has_pending = lambda: st["pending"]
    for name in ("_latch_exit", "_stop_required", "_reset_cycle_state", "_start_cycle", "_close_cycle"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def test_base_entry_then_bounded_safety_legs():
    stub, calls, st = _stub(up=True)
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0, 99.0))
    assert calls == [("buy", 1.0, 100.0)] and stub._cycle_active
    st.update(flat=False, positions=[SimpleNamespace(avg_px_open=100.0)])
    Cls.on_bar(stub, _sbar(95.0, 93.0, 94.0))
    assert calls[-1] == ("buy", 5.0, 94.0)
    stub._safety_legs = stub._current_so = 5
    calls.clear()
    Cls.on_bar(stub, _sbar(60.0, 50.0, 55.0))  # at the source leg cap: no further leg
    assert calls == []


def test_stop_touch_latches_reduce_only_exit_until_flat_without_entry():
    stub, calls, st = _stub(long=True, positions=[SimpleNamespace(avg_px_open=100.0)], up=True)
    stub._cycle_active = True
    Cls.on_bar(stub, _sbar(50.0, 45.0, 46.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._cycle_active is False
    st.update(flat=True, pending=True, positions=[])
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0, 99.0))
    assert stub._exit_pending is True
    st["pending"] = False
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0, 99.0))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "buy"]


def test_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    stub, calls, _ = _stub(long=True, positions=[])
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls, _ = _stub(long=True, positions=[SimpleNamespace(avg_px_open=100.0)])
    Cls.on_bar(stub, _sbar(50.0, 45.01, 46.0))  # adopted long, stop from avg_px_open not hit
    assert calls == []
    assert strategy_module.stop_loss_hit(100.0, 45.0, 55.0)
    assert not strategy_module.stop_loss_hit(100.0, 45.01, 55.0)
