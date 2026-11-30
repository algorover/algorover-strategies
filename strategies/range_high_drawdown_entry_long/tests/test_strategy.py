import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.range_high_drawdown_entry_long import strategy as strategy_module
from strategies.range_high_drawdown_entry_long.strategy import RangeHighDrawdownEntryLong, RangeHighDrawdownEntryLongConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.range_high_drawdown_entry_long import (
    RangeHighDrawdownEntryLong,
    RangeHighDrawdownEntryLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = RangeHighDrawdownEntryLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = RangeHighDrawdownEntryLong(config)
        self.assertEqual(strategy.config.range_window, 90)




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
        result = RangeHighDrawdownEntryLong._qty(stub, 100.0)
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
    return RangeHighDrawdownEntryLongConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RangeHighDrawdownEntryLong(_config())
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


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=False,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _advance=lambda bar, *a, **k: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        _take_profit_hit=lambda high: False,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(RangeHighDrawdownEntryLong, name), stub))
    return stub, calls, state


LOW_BREACH = 100.0 - 10.0  # entry 100: exact scaled boundary
HIGH_BREACH = 100.0 + 10.0


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=True)
    RangeHighDrawdownEntryLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_long_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signals=False)
    RangeHighDrawdownEntryLong.on_bar(stub, _market_bar(101.0, LOW_BREACH, LOW_BREACH + 0.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_uses_actual_average_entry_at_exact_boundary():
    stub, calls, _ = _bar_stub(short=True)
    RangeHighDrawdownEntryLong.on_bar(stub, _market_bar(HIGH_BREACH - 0.01, 99.0, 100.0))
    assert calls == []
    RangeHighDrawdownEntryLong.on_bar(stub, _market_bar(HIGH_BREACH, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_local_state_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    RangeHighDrawdownEntryLong.on_bar(stub, _market_bar(101.0, LOW_BREACH + 0.01, 100.0))
    assert calls == []
    RangeHighDrawdownEntryLong.on_bar(stub, _market_bar(101.0, LOW_BREACH, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    RangeHighDrawdownEntryLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=True)
    stub._exit_pending = True
    RangeHighDrawdownEntryLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    RangeHighDrawdownEntryLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=True)
    RangeHighDrawdownEntryLong.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def _tp_stub(**kw):
    stub, calls, state = _bar_stub(**kw)
    stub.config = SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0, take_profit_pct=3.0)
    stub._take_profit_price = 0.0
    stub._take_profit_hit = MethodType(RangeHighDrawdownEntryLong._take_profit_hit, stub)
    return stub, calls, state


def test_take_profit_closes_reduce_only():
    stub, calls, _ = _tp_stub(long=True)
    stub._take_profit_price = 103.0
    RangeHighDrawdownEntryLong.on_bar(stub, _market_bar(103.0, 99.0, 102.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._take_profit_price == 0.0


def test_restart_rebuilds_take_profit_from_avg_px_open():
    stub, calls, _ = _tp_stub(long=True, avg_px_open=100.0)
    RangeHighDrawdownEntryLong.on_bar(stub, _market_bar(102.9, 99.0, 102.0))
    assert calls == [] and stub._take_profit_price == pytest.approx(103.0)
    RangeHighDrawdownEntryLong.on_bar(stub, _market_bar(103.1, 99.0, 102.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_entry_sets_take_profit_only_after_sizing_approval():
    submitted = []
    stub = SimpleNamespace(config=SimpleNamespace(instrument_id=INSTRUMENT, take_profit_pct=3.0),
                           _take_profit_price=0.0, _qty=lambda price: None, submit_order=submitted.append,
                           order_factory=SimpleNamespace(market=lambda **kw: kw))
    RangeHighDrawdownEntryLong._enter(stub, OrderSide.BUY, 100.0)
    assert submitted == [] and stub._take_profit_price == 0.0
    stub._qty = lambda price: 1
    RangeHighDrawdownEntryLong._enter(stub, OrderSide.BUY, 100.0)
    assert submitted and stub._take_profit_price == pytest.approx(103.0)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5, 'order_fraction': 0.3},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RangeHighDrawdownEntryLong(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
