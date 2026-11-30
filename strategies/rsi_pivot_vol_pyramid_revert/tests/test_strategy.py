import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.rsi_pivot_vol_pyramid_revert import (
    RsiPivotVolPyramidRevert,
    RsiPivotVolPyramidRevertConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = RsiPivotVolPyramidRevertConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = RsiPivotVolPyramidRevert(config)
        self.assertEqual(strategy.config.rsi_period, 20)

    def test_advance_synthetic_bars(self):
        config = RsiPivotVolPyramidRevertConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_period=5,
            bar_size_lookback=10,
            warmup_days=20,
        )
        strategy = RsiPivotVolPyramidRevert(config)
        bar_type = config.bar_type
        for i in range(25):
            price = 100.0 + i * 0.2
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 2:.2f}"),
                low=Price.from_str(f"{price - 2:.2f}"),
                close=Price.from_str(f"{price + 0.5:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)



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

from strategies.rsi_pivot_vol_pyramid_revert import strategy as strategy_module  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
Cls = strategy_module.RsiPivotVolPyramidRevert
CfgCls = strategy_module.RsiPivotVolPyramidRevertConfig


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
    assert event["strategy_slug"] == "rsi-pivot-vol-pyramid-revert"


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
    assert 0 < strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


@pytest.mark.parametrize("overrides", [
    {"max_open_legs": 7},
    {"leg_fraction": 0.1},
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_add_leg_multiplier_and_last_allowed_leg(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    first = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    add = cfg.initial_capital * cfg.leverage * cfg.leg_fraction
    multiplier = cfg.leg_fraction / cfg.order_fraction
    last = _size(stub, multiplier, gross=first + add * (cfg.max_open_legs - 2))
    assert float(last) == pytest.approx(add / 200.0, abs=0.01)
    assert _event(capsys)["context"]["strategy_size_multiplier"] == pytest.approx(multiplier)
    envelope_cap = cfg.initial_capital * cfg.max_equivalent_leverage
    assert _size(stub, multiplier, gross=envelope_cap - add + 1.0) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _flow_stub(*, side=0, pending=False, state=None, avg=100.0, positions=None, legs=0):
    calls = []
    st = {"side": side, "pending": pending,
          "positions": ([SimpleNamespace(avg_px_open=avg)] if side else []) if positions is None else positions}
    sig = {"long_entry": False, "long_add": False, "short_entry": False, "short_add": False,
           **(state or {})}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["side"] > 0,
                                  is_net_short=lambda i: st["side"] < 0,
                                  is_flat=lambda i: st["side"] == 0),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None, _open_legs=legs,
        _pivot_low=90.0, _pivot_high=110.0, _entry_pivot_low=0.0, _entry_pivot_high=0.0,
        _advance=lambda bar, trade: sig,
        _has_pending=lambda: st["pending"],
        _long_tp=lambda close: None, _short_tp=lambda close: None,
        _enter=lambda side, price, initial: calls.append(("enter", side, initial)) or True,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_stop_required", "_avg_entry", "_reset_legs", "_open_first_leg"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _bar(high, low, close):
    return SimpleNamespace(bar_type="BT", high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, st = _flow_stub(side=1, legs=2, state={"short_entry": True})
    Cls.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still long: no entry
    Cls.on_bar(stub, _bar(101.0, 99.0, 100.0))
    st.update(side=0, positions=[])
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, True)
    assert stub._open_legs == 1 and stub._entry_pivot_high == 110.0


def test_add_legs_stop_at_source_limit():
    stub, calls, _ = _flow_stub(side=1, legs=4, state={"long_add": True})
    Cls.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, False)] and stub._open_legs == 5
    Cls.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert len(calls) == 1


def test_stop_loss_latches_reduce_only_exit_until_flat():
    stub, calls, st = _flow_stub(side=-1, legs=3, avg=100.0, state={"short_add": True})
    Cls.on_bar(stub, _bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)] and stub._open_legs == 0
    st.update(side=0, positions=[], pending=True)
    Cls.on_bar(stub, _bar(110.0, 99.0, 105.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    st["pending"] = False
    Cls.on_bar(stub, _bar(110.0, 99.0, 105.0))
    assert stub._exit_pending is False


def test_restart_position_without_average_entry_is_closed():
    stub, calls, _ = _flow_stub(side=1, positions=[])
    Cls.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
