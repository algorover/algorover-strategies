import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.stoch_rsi_pyramid_flip import StochRsiPyramidFlip, StochRsiPyramidFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = StochRsiPyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        )
        strategy = StochRsiPyramidFlip(config)
        self.assertEqual(strategy.config.long_threshold, 80.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.stoch_rsi_pyramid_flip import strategy as strategy_module  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]
Cls = strategy_module.StochRsiPyramidFlip
CfgCls = strategy_module.StochRsiPyramidFlipConfig


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


INSTRUMENT = _preset()["strategy"]["instrument_id"]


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
        result = Cls._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(initial_capital=10000.0, leverage=1.0, max_equivalent_leverage=4.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=10000.0, leverage=2.0, max_equivalent_leverage=4.0))
    _event(capsys)
    expected = 10000.0 * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2.0 * expected, abs=0.01)
    assert float(two) > float(one)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "stoch-rsi-pyramid-flip"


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
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.15)
    assert strategy.config.order_fraction * preset["strategy"]["max_pyramids"] <= strategy.config.max_total_exposure_fraction
    assert 0 < strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    assert manifest["taxonomy"]["directionality"] == "long_short"


@pytest.mark.parametrize("overrides", [{"max_pyramids": 2}, {"order_fraction": 0.2}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    legs = _preset()["strategy"]["max_pyramids"]
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    last = _size(stub, gross=leg * (legs - 1))
    assert float(last) == pytest.approx(leg / 200.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * legs) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert _size(stub, gross=leg * (legs - 1), reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _flow_stub(*, long=False, short=False, pending=False, ks=(50.0, 50.0), avg=100.0,
               positions=None, side=None, legs=0):
    calls = []
    st = {"long": long, "short": short, "pending": pending,
          "positions": ([SimpleNamespace(avg_px_open=avg)] if (long or short) else [])
          if positions is None else positions, "ks": list(ks)}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"], is_net_short=lambda i: st["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None, _side=side, _legs=legs,
        _best=0.0, _entry=0.0,
        _update=lambda bar: None,
        _current_k=lambda: st["ks"].pop(0) if len(st["ks"]) > 1 else st["ks"][0],
        _has_pending=lambda: st["pending"],
        _enter=lambda s, price: calls.append(("enter", s, price)) or True,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_stop_hit", "_avg_entry", "_reset_state", "_open_leg", "_is_flat"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _mbar(high, low, close):
    return SimpleNamespace(bar_type="BT", high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


CROSS_LONG = (70.0, 85.0)
CROSS_SHORT = (30.0, 15.0)
STOP = _preset()["strategy"]["stop_loss_pct"]


def test_flat_cross_opens_one_leg_and_same_side_add_stops_at_source_limit():
    stub, calls, st = _flow_stub(ks=CROSS_LONG)
    Cls.on_bar(stub, _mbar(100.5, 99.9, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert stub._side == "LONG" and stub._legs == 1
    st.update(long=True, positions=[SimpleNamespace(avg_px_open=100.0)], ks=list(CROSS_LONG))
    Cls.on_bar(stub, _mbar(100.2, 99.95, 100.1))
    assert len(calls) == 1  # max_pyramids 1: no add


def test_rejected_entry_does_not_change_leg_state():
    stub, calls, _ = _flow_stub(ks=CROSS_SHORT)
    stub._enter = lambda s, price: False
    Cls.on_bar(stub, _mbar(100.5, 99.9, 100.0))
    assert stub._side is None and stub._legs == 0


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, st = _flow_stub(short=True, ks=CROSS_LONG, side="SHORT", legs=1)
    Cls.on_bar(stub, _mbar(100.2, 99.95, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still short
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    st.update(short=False, positions=[], pending=True)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    st["pending"] = False
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub._side == "LONG"


def test_stop_loss_latches_reduce_only_exit_without_entry():
    stub, calls, st = _flow_stub(long=True, ks=CROSS_LONG, side="LONG", legs=1, avg=100.0)
    level = 100.0 * (100.0 - STOP) / 100.0
    Cls.on_bar(stub, _mbar(100.1, level, level))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._side is None
    st.update(long=False, positions=[], pending=True, ks=list(CROSS_LONG))
    Cls.on_bar(stub, _mbar(100.1, 99.9, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    st.update(pending=False, ks=[50.0, 50.0])
    Cls.on_bar(stub, _mbar(100.1, 99.9, 100.0))
    assert stub._exit_pending is False


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _flow_stub(short=True, side="SHORT", legs=1, avg=100.0)
    level = 100.0 * (100.0 + STOP) / 100.0
    Cls.on_bar(stub, _mbar(level - 0.01, level - 0.02, level - 0.01))
    assert not [c for c in calls if c[0] == "cancel"]
    stub2, calls2, _ = _flow_stub(short=True, side="SHORT", legs=1, avg=100.0)
    Cls.on_bar(stub2, _mbar(level, 99.9, 100.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_average_entry_is_closed():
    stub, calls, _ = _flow_stub(long=True, positions=[])
    Cls.on_bar(stub, _mbar(100.1, 99.9, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_rebuilds_stop_from_average_entry():
    stub, calls, _ = _flow_stub(long=True, avg=200.0)
    level = 200.0 * (100.0 - STOP) / 100.0
    Cls.on_bar(stub, _mbar(200.1, level, level))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_trailing_exit_closes_reduce_only():
    stub, calls, _ = _flow_stub(long=True, side="LONG", legs=1, avg=100.0)
    stub._best = 101.0
    Cls.on_bar(stub, _mbar(101.0, 100.3, 100.4))
    assert calls == [("close", INSTRUMENT, True)] and stub._deferred_entry is None


if __name__ == "__main__":
    unittest.main()
