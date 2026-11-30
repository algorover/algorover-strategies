import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.hour16_long_bracket import Hour16LongBracket, Hour16LongBracketConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


def _bar(close: float, when: datetime) -> Bar:
    ts = int(when.timestamp() * 1_000_000_000)
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=px,
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Hour16LongBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(config.entry_hour_utc, 16)

    def test_advance_smoke(self):
        strategy = Hour16LongBracket(
            Hour16LongBracketConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        start = datetime(2024, 6, 1, 12, tzinfo=timezone.utc)
        for i in range(12):
            when = start.replace(hour=(12 + i * 4) % 24)
            strategy._advance(_bar(70000.0 + i, when), trade=False)


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.hour16_long_bracket import strategy as strategy_module

STRATEGY_CLS = strategy_module.Hour16LongBracket
CONFIG_CLS = strategy_module.Hour16LongBracketConfig
SIZING = "_qty"
LEGACY_NOTIONAL = 0.3
STOP_PARAMS = ("stop_loss_pct", "hard_stop_loss_pct")
PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "INSTR-PERP.BINANCE"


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
        result = getattr(STRATEGY_CLS, SIZING)(stub, 100.0)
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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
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


def _preset_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_preset_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close, open_=None, bar_type=None, ts=0):
    return SimpleNamespace(bar_type=bar_type or BAR, high=_price(high), low=_price(low),
                           close=_price(close), open=_price(close if open_ is None else open_),
                           ts_event=ts, ts_init=ts)


def _orders(calls):
    return [c for c in calls if c[0] in ("cancel", "close", "enter", "submit")]


BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
TS16 = int(datetime(2026, 9, 1, 16, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
TS20 = int(datetime(2026, 9, 1, 20, tzinfo=timezone.utc).timestamp() * 1_000_000_000)


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
              tp=None, sl=None, enter_ok=True):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}

    def enter(side, price):
        calls.append(("enter", side, price))
        return enter_ok

    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _entry_price=None, _take_profit_price=tp, _stop_price=sl,
        _advance=lambda bar, trade: trade,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=enter,
    )
    for name in ("_risk_exit_hit", "_latch_exit", "_set_bracket", "_clear_bracket", "_hour_entry"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, state


def test_hour16_flat_entry_sets_bracket_only_when_submitted():
    stub, calls, _ = _bar_stub()
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0, ts=TS20))
    assert _orders(calls) == []
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0, ts=TS16))
    assert _orders(calls) == [("enter", OrderSide.BUY, 100.0)]
    assert stub._take_profit_price == pytest.approx(100.4)
    assert stub._stop_price == pytest.approx(99.8)
    stub, calls, _ = _bar_stub(enter_ok=False)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0, ts=TS16))
    assert stub._stop_price is None


def test_hour16_refreshes_bracket_while_long_without_adding():
    stub, calls, _ = _bar_stub(long=True, tp=110.0, sl=90.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(100.1, 99.9, 100.0, ts=TS16))
    assert _orders(calls) == []
    assert stub._stop_price == pytest.approx(99.8)


def test_source_stop_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True, tp=110.0, sl=99.8)
    STRATEGY_CLS.on_bar(stub, _market_bar(100.5, 99.8, 100.0, ts=TS20))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price is None


def test_hard_stop_from_avg_px_open_bounds_reanchored_bracket():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, tp=110.0, sl=90.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(99.0, 98.01, 98.5, ts=TS20))
    assert _orders(calls) == []
    STRATEGY_CLS.on_bar(stub, _market_bar(99.0, 98.0, 98.5, ts=TS20))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_rebuilds_bracket_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(200.5, 199.7, 200.0, ts=TS20))
    assert _orders(calls) == []
    assert stub._stop_price == pytest.approx(199.6) and stub._take_profit_price == pytest.approx(200.8)
    STRATEGY_CLS.on_bar(stub, _market_bar(200.5, 199.6, 200.0, ts=TS20))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0, ts=TS20))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True)
    stub._exit_pending = True
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0, ts=TS16))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0, ts=TS16))
    assert stub._exit_pending is False and ("enter", OrderSide.BUY, 100.0) in calls


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.00001},
    {"profit_target_pct": 1.0},
    {"hard_stop_loss_pct": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_preset_config(**overrides))
