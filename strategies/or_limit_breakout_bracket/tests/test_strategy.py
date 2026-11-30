import ast
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.or_limit_breakout_bracket import OrLimitBreakoutBracket, OrLimitBreakoutBracketConfig
from strategies.or_limit_breakout_bracket import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = OrLimitBreakoutBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.tp_multiplier, 2.0)

    def test_sync_session_path(self):
        strategy = OrLimitBreakoutBracket(
            OrLimitBreakoutBracketConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            )
        )
        bar_type = strategy.config.bar_type
        base = 50000.0
        # 2026-08-17 14:00 UTC = 10:00 ET (post opening-range lock)
        base_ts = 1_755_422_400_000_000_000
        for i in range(10):
            close = base + i * 100.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 50:.2f}"),
                high=Price.from_str(f"{close + 200:.2f}"),
                low=Price.from_str(f"{close - 200:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=base_ts + i * 3_600_000_000_000,
                ts_init=base_ts + i * 3_600_000_000_000,
            )
            strategy._sync_session(bar, trade=True)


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
        result = OrLimitBreakoutBracket._qty(stub, 100.0)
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
    return OrLimitBreakoutBracketConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = OrLimitBreakoutBracket(_config())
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



BAR = BarType.from_str(f"{INSTRUMENT}-1-HOUR-LAST-EXTERNAL")
NOON_NY = int(datetime(2026, 7, 1, 16, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
EOD_NY = int(datetime(2026, 7, 1, 19, tzinfo=timezone.utc).timestamp() * 1_000_000_000)


def _market_bar(high, low, ts=NOON_NY):
    return SimpleNamespace(bar_type=BAR, ts_event=ts, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low))


def _bar_stub(*, long=False, short=False, pending=False, stop=95.0, target=110.0):
    calls = []
    state = {"long": long, "short": short}
    stub = SimpleNamespace(
        signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, allow_long=True, allow_short=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        _exit_pending=False, _stop_price=stop, _target_price=target, _entry_price=100.0,
        _direction_set=True, _direction_up=True, _order_placed=False,
        _sync_session=lambda bar, trade: calls.append(("sync",)),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_bracket_hit", "_latch_exit", "_clear_trade_state"):
        setattr(stub, name, MethodType(getattr(OrLimitBreakoutBracket, name), stub))
    return stub, calls, state


def test_range_edge_stop_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True)
    OrLimitBreakoutBracket.on_bar(stub, _market_bar(101.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True), ("sync",)]
    assert stub._exit_pending is True and stub._stop_price == 0.0


def test_inside_brackets_holds_and_session_still_tracks():
    stub, calls, _ = _bar_stub(short=True, stop=105.0, target=90.0)
    OrLimitBreakoutBracket.on_bar(stub, _market_bar(104.9, 90.1))
    assert calls == [("sync",)]


def test_restart_without_bracket_state_closes_through_latch():
    stub, calls, _ = _bar_stub(long=True, stop=0.0, target=0.0)
    OrLimitBreakoutBracket.on_bar(stub, _market_bar(101.0, 99.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_eod_flatten_uses_latch():
    stub, calls, _ = _bar_stub(long=True)
    OrLimitBreakoutBracket.on_bar(stub, _market_bar(101.0, 99.0, ts=EOD_NY))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True)
    stub._exit_pending = True
    OrLimitBreakoutBracket.on_bar(stub, _market_bar(101.0, 99.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    OrLimitBreakoutBracket.on_bar(stub, _market_bar(101.0, 99.0))
    # Latch released; the exited trade's levels are cleared so the day is not re-entered.
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]


def test_flat_limit_touch_enters_once():
    stub, calls, _ = _bar_stub()
    OrLimitBreakoutBracket.on_bar(stub, _market_bar(101.0, 99.0))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub._order_placed is True


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        OrLimitBreakoutBracket(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
