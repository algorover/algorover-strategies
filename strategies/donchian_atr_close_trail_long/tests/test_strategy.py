import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.donchian_atr_close_trail_long import (
    DonchianAtrCloseTrailLong,
    DonchianAtrCloseTrailLongConfig,
)


def _day_bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 10:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(5000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DonchianAtrCloseTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        DonchianAtrCloseTrailLong(config)

    def test_indicator_path_warms(self):
        config = DonchianAtrCloseTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DonchianAtrCloseTrailLong(config)
        levels = None
        for i in range(40):
            c = 50000.0 + math.sin(i / 3.0) * 2000.0
            levels = strategy._advance(_day_bar(c + 100, c - 100, c, i + 1), trade=False)
        self.assertIsNotNone(levels)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide as _V3Side
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.donchian_atr_close_trail_long import strategy as strategy_module
from strategies.donchian_atr_close_trail_long.strategy import DonchianAtrCloseTrailLong, DonchianAtrCloseTrailLongConfig

PACKAGE = _V3Path(__file__).resolve().parents[1]
V3_SLUG = "donchian-atr-close-trail-long"


def _preset() -> dict:
    return _v3_json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _v3_json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0, **kwargs):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DonchianAtrCloseTrailLong._qty(stub, price, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == V3_SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return DonchianAtrCloseTrailLongConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DonchianAtrCloseTrailLong(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DonchianAtrCloseTrailLong(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    c = strategy.config
    for venue in preset["backtest"]["venues"].values():
        assert c.initial_capital == venue["starting_balance"]
        assert c.leverage == venue.get("default_leverage", 1.0)
    assert c.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.3)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = _preset()["strategy"]["instrument_id"]
SIGNAL_BAR = _V3BarType.from_str(_preset()["strategy"]["bar_type"])


def _long_stub(*, long=False, pending=False, **attrs):
    calls = []
    state = {"positions": [SimpleNamespace(avg_px_open=100.0)] if long else []}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(**dict(_preset()["strategy"], instrument_id=INSTRUMENT)),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda *args: calls.append(("enter", *args)),
        **attrs,
    )
    for name in ("_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(DonchianAtrCloseTrailLong, name), stub))
    return stub, calls, state


def _market_bar(high, low, close, open_=None):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: open_))


LEVELS = {"prev_upper": 105.0, "prev_lower": 95.0, "prev_atr_floor": 97.0}


def _stub(levels=LEVELS, **kw):
    return _long_stub(_advance=lambda bar, trade: levels, **kw)


def test_v3_flat_breakout_enters_long_only():
    stub, calls, _ = _stub()
    DonchianAtrCloseTrailLong.on_bar(stub, _market_bar(106.0, 100.0, 105.0))
    assert calls == [("enter", 105.0)]
    stub2, calls2, _ = _stub(pending=True)
    DonchianAtrCloseTrailLong.on_bar(stub2, _market_bar(106.0, 100.0, 105.0))
    assert calls2 == []


@pytest.mark.parametrize("close,hit", [(97.5, False), (97.0, True), (94.0, True)])
def test_v3_trailing_stop_cancels_closes_reduce_only_and_latches(close, hit):
    stub, calls, _ = _stub(long=True)
    DonchianAtrCloseTrailLong.on_bar(stub, _market_bar(100.0, 90.0, close))
    if hit:
        assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
        assert stub._exit_pending is True
    else:
        assert calls == []


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True)
    stub._exit_pending = True
    DonchianAtrCloseTrailLong.on_bar(stub, _market_bar(106.0, 100.0, 105.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    DonchianAtrCloseTrailLong.on_bar(stub, _market_bar(106.0, 100.0, 105.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 105.0)


if __name__ == "__main__":
    unittest.main()
