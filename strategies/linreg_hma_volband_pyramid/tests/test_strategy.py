import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.linreg_hma_volband_pyramid import (
    LinregHmaVolbandPyramid,
    LinregHmaVolbandPyramidConfig,
)
from strategies.linreg_hma_volband_pyramid import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = LinregHmaVolbandPyramidConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = LinregHmaVolbandPyramid(config)
        self.assertEqual(strategy.config.max_pyramids, 5)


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
        result = LinregHmaVolbandPyramid._qty(stub, 100.0)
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
    assert one == pytest.approx(100000.0 * 1.0 * 0.2 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "linreg-hma-volband-pyramid"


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


def test_last_pyramid_leg_fits_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    legs = int(cfg.max_pyramids)
    assert _size(stub, gross=leg * (legs - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * legs) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    # A reserved (still pending) leg counts like a filled one.
    assert _size(stub, gross=leg * (legs - 1), reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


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


def _bar_stub(*, long=False, pending=False, signal=False, avg_px_open=100.0,
              quantity=1.0, open_positions=None, legs=0):
    calls = []
    positions = ([SimpleNamespace(avg_px_open=avg_px_open, quantity=quantity)] if long else [])
    state = {"positions": positions if open_positions is None else open_positions}
    cfg = {**_preset()["strategy"]}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, minute_bar_type=None,
        instrument=SimpleNamespace(multiplier=1.0),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _legs=legs, _stop_price=0.0, _take_profit_price=0.0,
        _advance_hourly=lambda close, trade: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter_leg=lambda price: calls.append(("enter", price)) or True,
    )
    for name in ("_latch_exit", "_restore_legs", "_entry_price", "_refresh_brackets",
                 "_bracket_hit", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(LinregHmaVolbandPyramid, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_pyramid_adds_until_source_leg_bound():
    stub, calls, _ = _bar_stub(long=True, legs=4, signal=True, quantity=0.8 * 1000)
    LinregHmaVolbandPyramid.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)] and stub._legs == 5
    LinregHmaVolbandPyramid.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)] and stub._legs == 5


def test_stop_hit_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, legs=2, signal=True, avg_px_open=100.0)
    # stop = entry - close * 10% = 100 - 91 * 0.1 = 90.9
    LinregHmaVolbandPyramid.on_bar(stub, _market_bar(92.0, 90.9, 91.0))
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True and stub._legs == 0


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=True)
    stub._exit_pending = True
    LinregHmaVolbandPyramid.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    LinregHmaVolbandPyramid.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_restart_rebuilds_legs_and_stop_from_average_entry():
    # Restart: no leg or bracket state; three legs of 0.2 x 100000 at 100 are open.
    stub, calls, _ = _bar_stub(long=True, legs=0, avg_px_open=100.0, quantity=600.0)
    LinregHmaVolbandPyramid.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert stub._legs == 3 and calls == []
    assert stub._stop_price == pytest.approx(100.0 - 96.0 * 0.10)
    LinregHmaVolbandPyramid.on_bar(stub, _market_bar(92.0, 90.9, 91.0))
    assert calls == [("cancel",), ("close", True)]


def test_net_long_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], signal=True)
    LinregHmaVolbandPyramid.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return LinregHmaVolbandPyramidConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.25},
    {"max_pyramids": 6},
    {"max_total_exposure_fraction": 1.2},
    {"loss_pct": 0.05},
    {"loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        LinregHmaVolbandPyramid(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = LinregHmaVolbandPyramid(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    c = strategy.config
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.2)
    assert c.order_fraction * c.max_pyramids <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {r["kind"] for r in manifest["risk_controls"]}
