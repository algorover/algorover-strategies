import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.random_entry_atr_scaled_exit import strategy as strategy_module
from strategies.random_entry_atr_scaled_exit.strategy import RandomEntryAtrScaledExit, RandomEntryAtrScaledExitConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"

import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.random_entry_atr_scaled_exit import (
    RandomEntryAtrScaledExit,
    RandomEntryAtrScaledExitConfig,
)


def _bar(close: float, ts: int, *, spread: float = 100.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - spread * 0.1:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = RandomEntryAtrScaledExitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertIsNotNone(RandomEntryAtrScaledExit(config))

    def test_advance_synthetic_bars(self):
        strategy = RandomEntryAtrScaledExit(
            RandomEntryAtrScaledExitConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ),
        )
        price = 50000.0
        for i in range(25):
            price += (i % 5 - 2) * 50.0
            strategy._advance(_bar(price, (i + 1) * 3_600_000_000), trade=False)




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
        result = RandomEntryAtrScaledExit._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    return RandomEntryAtrScaledExitConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RandomEntryAtrScaledExit(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds



def _market_bar(close, ts=5):
    return SimpleNamespace(ts_event=ts, high=SimpleNamespace(as_double=lambda: close + 1.0),
                           low=SimpleNamespace(as_double=lambda: close - 1.0),
                           close=SimpleNamespace(as_double=lambda: close))


ROLL_TO_LONG = 2.0  # (14 * 2) % 17 == 11


def _stub(*, positions=(), pending=False, qty=1.0):
    calls = []
    held = {"positions": list(positions)}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_atr_mult=1.2, take_profit_atr_mult=0.8),
        instrument=SimpleNamespace(make_qty=lambda raw, round_down: SimpleNamespace(raw=int(raw * 100), value=raw)),
        cache=SimpleNamespace(positions_open=lambda **kw: held["positions"]),
        _atr=SimpleNamespace(update_raw=lambda *a: None, initialized=True, value=10.0),
        _entry_roll=1.0, _entry_price=0.0, _stop_price=0.0, _tp_atr=0.0,
        _tp1_done=False, _tp2_done=False, _is_long=False, _is_short=False, _exit_pending=False,
        _MOD=RandomEntryAtrScaledExit._MOD,
        _has_pending=lambda: pending,
        _qty=lambda price: qty,
        submit_order=lambda order: calls.append(("submit", order)),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_advance", "_open", "_manage_position", "_partial_close", "_close_all",
                 "_latch_exit", "_is_flat", "_reset_position_state"):
        setattr(stub, name, MethodType(getattr(RandomEntryAtrScaledExit, name), stub))
    return stub, calls, held


def test_entry_roll_opens_through_sizing_path():
    stub, calls, _ = _stub()
    stub._entry_roll = ROLL_TO_LONG
    stub._advance(_market_bar(100.0), trade=True)
    assert len(calls) == 1 and calls[0][1]["order_side"] == OrderSide.BUY
    assert "reduce_only" not in calls[0][1]
    assert stub._is_long and stub._stop_price == pytest.approx(88.0)


def test_rejected_sizing_leaves_no_trade_state():
    stub, calls, _ = _stub(qty=None)
    stub._entry_roll = ROLL_TO_LONG
    stub._advance(_market_bar(100.0), trade=True)
    assert calls == [] and not stub._is_long


def test_atr_stop_latches_reduce_only_close():
    pos = SimpleNamespace(quantity=3.0, is_long=True)
    stub, calls, _ = _stub(positions=[pos])
    stub._is_long, stub._entry_price, stub._stop_price, stub._tp_atr = True, 100.0, 88.0, 8.0
    stub._advance(_market_bar(87.0, ts=7), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and not stub._is_long


def test_partial_take_profit_is_reduce_only_from_actual_position():
    pos = SimpleNamespace(quantity=3.0, is_long=True)
    stub, calls, _ = _stub(positions=[pos])
    stub._is_long, stub._entry_price, stub._stop_price, stub._tp_atr = True, 100.0, 88.0, 8.0
    stub._advance(_market_bar(109.0, ts=7), trade=True)
    order = calls[-1][1]
    assert order["reduce_only"] is True and order["order_side"] == OrderSide.SELL
    assert order["quantity"].value == pytest.approx(1.0)
    assert stub._tp1_done and stub._stop_price == pytest.approx(101.0)


def test_restart_without_trade_state_closes_through_latch():
    stub, calls, _ = _stub(positions=[SimpleNamespace(quantity=1.0, is_long=True)])
    stub._entry_roll = ROLL_TO_LONG
    stub._advance(_market_bar(100.0), trade=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not stub._is_long


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True)
    stub._exit_pending = True
    stub._entry_roll = ROLL_TO_LONG
    stub._advance(_market_bar(100.0), trade=True)
    assert stub._exit_pending is True and calls == [("cancel", INSTRUMENT)]
    stub._has_pending = lambda: False
    stub._entry_roll = ROLL_TO_LONG
    stub._advance(_market_bar(100.0), trade=True)
    assert stub._exit_pending is False and calls[-1][0] == "submit"


def test_open_trade_does_not_add():
    pos = SimpleNamespace(quantity=3.0, is_long=True)
    stub, calls, _ = _stub(positions=[pos])
    stub._is_long, stub._entry_price, stub._stop_price, stub._tp_atr = True, 100.0, 88.0, 8.0
    stub._tp1_done = stub._tp2_done = True
    stub._entry_roll = ROLL_TO_LONG
    stub._advance(_market_bar(100.0, ts=7), trade=True)
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5, 'order_fraction': 0.3},
    {'leverage': 0.5},
    {'stop_loss_atr_mult': 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RandomEntryAtrScaledExit(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
