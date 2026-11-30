import unittest
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.donchian_midline_asymmetric import (
    DonchianMidlineAsymmetric,
    DonchianMidlineAsymmetricConfig,
)
from strategies.donchian_midline_asymmetric import strategy as strategy_module
from nautilus_trader.model.enums import OrderSide

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 20:.2f}"),
        high=Price.from_str(f"{close + 80:.2f}"),
        low=Price.from_str(f"{close - 80:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DonchianMidlineAsymmetricConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        strategy = DonchianMidlineAsymmetric(config)
        self.assertEqual(strategy.config.dc_period, 20)

    def test_advance_synthetic_bars(self):
        config = DonchianMidlineAsymmetricConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        strategy = DonchianMidlineAsymmetric(config)
        price = 50000.0
        for i in range(30):
            price += (i % 5 - 2) * 100.0
            strategy._advance(_bar(price, i + 1), trade=False)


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
        result = DonchianMidlineAsymmetric._qty(stub, 100.0)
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
    cfg = _preset()["strategy"]
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "donchian-midline-asymmetric"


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


def _manifest_checks(preset, manifest):
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    return definitions


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signals=None):
    calls = []
    state = {"positions": [object()] if (long or short) else [], "pending": pending}
    stub = SimpleNamespace(
        signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _deferred_entry=None,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: state["pending"],
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    stub._is_flat = MethodType(DonchianMidlineAsymmetric._is_flat, stub)
    return stub, calls, state


def _market_bar(close):
    return SimpleNamespace(bar_type=BAR, close=SimpleNamespace(as_double=lambda: close))


LONG = (True, False, False, False)
SHORT = (False, False, True, False)


def test_flip_closes_reduce_only_first_and_opens_only_after_flat():
    stub, calls, state = _bar_stub(short=True, signals=LONG)
    DonchianMidlineAsymmetric.on_bar(stub, _market_bar(101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    DonchianMidlineAsymmetric.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_reversal_does_not_open_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT)
    DonchianMidlineAsymmetric.on_bar(stub, _market_bar(99.0))
    DonchianMidlineAsymmetric.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls == [("close", INSTRUMENT, True)]
    stub2, calls2, state2 = _bar_stub(long=True, signals=SHORT)
    DonchianMidlineAsymmetric.on_bar(stub2, _market_bar(99.0))
    state2["positions"] = []
    state2["pending"] = True
    DonchianMidlineAsymmetric.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_deferred_entry_expires_with_next_bar():
    stub, calls, state = _bar_stub(short=True, signals=LONG)
    DonchianMidlineAsymmetric.on_bar(stub, _market_bar(101.0))
    stub._advance = lambda bar, trade: None
    DonchianMidlineAsymmetric.on_bar(stub, _market_bar(102.0))
    state["positions"] = []
    DonchianMidlineAsymmetric.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_flat_entry_and_same_side_hold():
    stub, calls, _ = _bar_stub(signals=SHORT)
    DonchianMidlineAsymmetric.on_bar(stub, _market_bar(99.0))
    assert calls == [("enter", OrderSide.SELL, 99.0)]
    stub2, calls2, _ = _bar_stub(short=True, signals=SHORT)
    DonchianMidlineAsymmetric.on_bar(stub2, _market_bar(99.0))
    stub3, calls3, _ = _bar_stub(pending=True, signals=LONG)
    DonchianMidlineAsymmetric.on_bar(stub3, _market_bar(99.0))
    assert calls2 == [] and calls3 == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DonchianMidlineAsymmetricConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DonchianMidlineAsymmetric(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DonchianMidlineAsymmetric(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert profile["shorting_required"] is True
    assert manifest["taxonomy"]["directionality"] == "long_short"
    _manifest_checks(preset, manifest)


if __name__ == "__main__":
    unittest.main()
