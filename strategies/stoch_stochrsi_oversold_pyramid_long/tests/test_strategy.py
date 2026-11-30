import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.stoch_stochrsi_oversold_pyramid_long import (
    StochStochrsiOversoldPyramidLong,
    StochStochrsiOversoldPyramidLongConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 200:.2f}"),
        low=Price.from_str(f"{close - 200:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = StochStochrsiOversoldPyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = StochStochrsiOversoldPyramidLong(config)
        self.assertEqual(strategy.config.period_k, 66)

    def test_advance_synthetic_bars(self):
        config = StochStochrsiOversoldPyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = StochStochrsiOversoldPyramidLong(config)
        price = 95000.0
        for i in range(150):
            price += 100.0 if i % 4 == 0 else -50.0
            result = strategy._advance(_bar(price, i + 1), trade=False)
        self.assertIsNone(result)
        result = strategy._advance(_bar(price, 151), trade=True)
        self.assertIsNone(result)
        result = strategy._advance(_bar(price + 50.0, 152), trade=True)
        self.assertIsInstance(result, dict)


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

from strategies.stoch_stochrsi_oversold_pyramid_long import strategy as strategy_module  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]
Cls = strategy_module.StochStochrsiOversoldPyramidLong
CfgCls = strategy_module.StochStochrsiOversoldPyramidLongConfig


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
    assert event["strategy_slug"] == "stoch-stochrsi-oversold-pyramid-long"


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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction * preset["strategy"]["max_entries"] <= strategy.config.max_total_exposure_fraction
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
    assert manifest["taxonomy"]["directionality"] == "long_only"


@pytest.mark.parametrize("overrides", [{"max_entries": 4}, {"order_fraction": 0.34}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    legs = _preset()["strategy"]["max_entries"]
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    last = _size(stub, gross=leg * (legs - 1))
    assert float(last) == pytest.approx(leg / 200.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * legs) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert _size(stub, gross=leg * (legs - 1), reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _flow_stub(*, long=False, pending=False, signals=None, avg=100.0, positions=None, count=0):
    calls = []
    st = {"long": long, "pending": pending,
          "positions": ([SimpleNamespace(avg_px_open=avg)] if long else []) if positions is None else positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _entry_count=count,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: st["pending"],
        _enter=lambda price: calls.append(("leg", price)) or True,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_stop_hit"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _mbar(high, low, close):
    return SimpleNamespace(bar_type="BT", high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


ENTRY = {"entry": True, "exit": False}
STOP = _preset()["strategy"]["stop_loss_pct"]


def test_legs_stop_at_source_limit_and_wait_for_pending():
    legs = _preset()["strategy"]["max_entries"]
    stub, calls, _ = _flow_stub(long=True, signals=ENTRY, count=legs - 1)
    Cls.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("leg", 100.0)] and stub._entry_count == legs
    Cls.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("leg", 100.0)]
    stub2, calls2, _ = _flow_stub(long=True, signals=ENTRY, count=1, pending=True)
    Cls.on_bar(stub2, _mbar(101.0, 99.0, 100.0))
    assert calls2 == []


def test_rejected_leg_is_not_counted():
    stub, calls, _ = _flow_stub(signals=ENTRY)
    stub._enter = lambda price: False
    Cls.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert stub._entry_count == 0


def test_overbought_exit_closes_reduce_only_and_resets_legs():
    stub, calls, _ = _flow_stub(long=True, signals={"entry": False, "exit": True}, count=3)
    Cls.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._entry_count == 0


def test_stop_loss_latches_reduce_only_exit_until_flat():
    stub, calls, st = _flow_stub(long=True, signals=ENTRY, count=2, avg=100.0)
    level = 100.0 - STOP
    Cls.on_bar(stub, _mbar(101.0, level + 0.01, 100.0))
    assert calls == [("leg", 100.0)]
    calls.clear()
    Cls.on_bar(stub, _mbar(101.0, level, level))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._entry_count == 0 and stub._exit_pending is True
    st.update(long=False, positions=[], pending=True)
    Cls.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "leg"]
    st["pending"] = False
    Cls.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False


def test_restart_position_without_average_entry_is_closed():
    stub, calls, _ = _flow_stub(long=True, positions=[], signals=ENTRY)
    Cls.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_rebuilds_stop_from_average_entry():
    stub, calls, _ = _flow_stub(long=True, avg=200.0, signals={"entry": False, "exit": False})
    level = 200.0 * (100.0 - STOP) / 100.0
    Cls.on_bar(stub, _mbar(201.0, level, level))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


if __name__ == "__main__":
    unittest.main()
