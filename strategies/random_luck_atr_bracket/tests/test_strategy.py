import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.random_luck_atr_bracket import strategy as strategy_module
from strategies.random_luck_atr_bracket.strategy import RandomLuckAtrBracket, RandomLuckAtrBracketConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"

import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.random_luck_atr_bracket import RandomLuckAtrBracket, RandomLuckAtrBracketConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = RandomLuckAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = RandomLuckAtrBracket(config)
        self.assertEqual(strategy.config.atr_period, 20)

    def test_atr_warmup(self):
        config = RandomLuckAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = RandomLuckAtrBracket(config)
        for i in range(25):
            strategy._atr.handle_bar(_bar(50000.0 + i, (i + 1) * 86_400_000_000_000))
        self.assertTrue(strategy._atr.initialized)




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
        result = RandomLuckAtrBracket._qty(stub, 100.0)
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
    return RandomLuckAtrBracketConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RandomLuckAtrBracket(_config())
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


BAR = BarType.from_str(f"{INSTRUMENT}-1-DAY-LAST-EXTERNAL")
MONDAY_NS = 1_767_571_200_000_000_000  # 2026-01-05 00:00 UTC, Pine dayofweek 2
SUNDAY_NS = MONDAY_NS - 86_400_000_000_000


def _market_bar(high, low, close, ts=MONDAY_NS):
    return SimpleNamespace(bar_type=BAR, ts_event=ts, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, stop=0.0, target=0.0, entered=True):
    calls = []
    stub = SimpleNamespace(
        signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, day_of_week=1),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        _atr=SimpleNamespace(handle_bar=lambda bar: None, initialized=True, value=5.0),
        _exit_pending=False, _stop_price=stop, _take_profit_price=target,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or entered,
    )
    for name in ("_bracket_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(RandomLuckAtrBracket, name), stub))
    return stub, calls


def test_flat_on_selected_weekday_enters_through_sizing_and_arms_bracket():
    stub, calls = _bar_stub()
    RandomLuckAtrBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0, ts=SUNDAY_NS))
    assert len(calls) == 1 and calls[0][0] == "enter" and calls[0][2] == 100.0
    if calls[0][1] == OrderSide.BUY:
        assert (stub._stop_price, stub._take_profit_price) == (95.0, 105.0)
    else:
        assert (stub._stop_price, stub._take_profit_price) == (105.0, 95.0)


def test_rejected_entry_leaves_no_bracket_state():
    stub, calls = _bar_stub(entered=False)
    RandomLuckAtrBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0, ts=SUNDAY_NS))
    assert stub._stop_price == 0.0 and stub._take_profit_price == 0.0


def test_other_weekday_does_not_enter():
    stub, calls = _bar_stub()
    RandomLuckAtrBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0, ts=MONDAY_NS))
    assert calls == []


def test_long_stop_latches_reduce_only_close():
    stub, calls = _bar_stub(long=True, stop=95.0, target=105.0)
    RandomLuckAtrBracket.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0


def test_short_inside_bracket_holds_without_adding():
    stub, calls = _bar_stub(short=True, stop=105.0, target=95.0)
    RandomLuckAtrBracket.on_bar(stub, _market_bar(104.9, 95.1, 100.0, ts=SUNDAY_NS))
    assert calls == []


def test_restart_without_bracket_state_closes_through_latch():
    stub, calls = _bar_stub(long=True)
    RandomLuckAtrBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls = _bar_stub(pending=True)
    stub._exit_pending = True
    RandomLuckAtrBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0, ts=SUNDAY_NS))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    RandomLuckAtrBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0, ts=SUNDAY_NS))
    assert stub._exit_pending is False and calls[-1][0] == "enter"


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5, 'order_fraction': 0.3},
    {'leverage': 0.5},
    {'day_of_week': 8},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RandomLuckAtrBracket(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
