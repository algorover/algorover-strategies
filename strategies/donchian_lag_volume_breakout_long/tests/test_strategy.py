import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.donchian_lag_volume_breakout_long import (
    DonchianLagVolumeBreakoutLong,
    DonchianLagVolumeBreakoutLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DonchianLagVolumeBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DonchianLagVolumeBreakoutLong(config)
        self.assertEqual(strategy.config.channel_length, 27)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.donchian_lag_volume_breakout_long import strategy as strategy_module
from strategies.donchian_lag_volume_breakout_long.strategy import DonchianLagVolumeBreakoutLong, DonchianLagVolumeBreakoutLongConfig

PACKAGE = _V3Path(__file__).resolve().parents[1]
SLUG = "donchian-lag-volume-breakout-long"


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DonchianLagVolumeBreakoutLong._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = base["initial_capital"] * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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
    return DonchianLagVolumeBreakoutLongConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DonchianLagVolumeBreakoutLong(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DonchianLagVolumeBreakoutLong(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()


# --- V3 order-path behaviour --------------------------------------------------------

INSTRUMENT = "BTCUSDT-PERP.BINANCE"
SIGNAL_BAR = _V3BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
CLS = DonchianLagVolumeBreakoutLong


def _market_bar(close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, bands=(110.0, 100.0, True)):
    calls = []
    state = {"pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        _exit_pending=False,
        _update=lambda bar: bands,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    stub._latch_exit = MethodType(CLS._latch_exit, stub)
    return stub, calls, state


def test_v3_breakout_enters_long_once_when_flat():
    stub, calls, _ = _bar_stub()
    CLS.on_bar(stub, _market_bar(111.0))
    assert calls == [("enter", OrderSide.BUY, 111.0)]
    stub2, calls2, _ = _bar_stub(long=True)
    CLS.on_bar(stub2, _market_bar(111.0))
    assert calls2 == []


def test_v3_middle_band_exit_cancels_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True)
    CLS.on_bar(stub, _market_bar(99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(111.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _market_bar(111.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 111.0)


def test_v3_pending_order_blocks_new_entry():
    stub, calls, _ = _bar_stub(pending=True)
    CLS.on_bar(stub, _market_bar(111.0))
    assert calls == []
