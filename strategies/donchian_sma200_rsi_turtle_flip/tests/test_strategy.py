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

from strategies.donchian_sma200_rsi_turtle_flip import (
    DonchianSma200RsiTurtleFlip,
    DonchianSma200RsiTurtleFlipConfig,
)
from strategies.donchian_sma200_rsi_turtle_flip import strategy as strategy_module
from nautilus_trader.model.enums import OrderSide

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"

BAR_TYPE = BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = (index + 1) * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 1:.2f}"),
        high=Price.from_str(f"{close + 5:.2f}"),
        low=Price.from_str(f"{close - 5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DonchianSma200RsiTurtleFlipConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(DonchianSma200RsiTurtleFlip(config).config.donchian_entry_length, 15)

    def test_advance_smoke(self):
        strategy = DonchianSma200RsiTurtleFlip(
            DonchianSma200RsiTurtleFlipConfig(
                instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                sma_period=20,
                warmup_days=30,
            ),
        )
        for i in range(60):
            strategy._advance(_bar(100.0 + i, i), trade=False)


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
        result = DonchianSma200RsiTurtleFlip._qty(stub, 100.0)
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
    assert event["strategy_slug"] == "donchian-sma200-rsi-turtle-flip"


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


def test_last_allowed_unit_fits_envelope_and_next_unit_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    unit = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, gross=unit * (cfg.max_units - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=unit * cfg.max_units) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    # A pending unit counts the same as a filled one.
    assert _size(stub, gross=unit * (cfg.max_units - 1), reserved=unit) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


class _Atr:
    initialized = True
    value = 5.0


def _bar_stub(*, long=False, short=False, pending=False, signals=None, units=1, trail=None,
              avg=100.0):
    calls = []
    state = {"positions": [SimpleNamespace(avg_px_open=avg)] if (long or short) else [],
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR_TYPE, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, max_units=3, atr_multiplier_stop=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _atr=_Atr(), _units=units, _trail_stop=trail, _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    stub._enter = lambda side, price: calls.append(("enter", side, price)) or True
    for name in ("_open_first_unit", "_defer_reversal", "_latch_exit", "_is_flat", "_avg_px",
                 "_flatten", "_reset_trail"):
        setattr(stub, name, MethodType(getattr(DonchianSma200RsiTurtleFlip, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR_TYPE, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


NONE = (False, False, False, False, False, False)
ADD_LONG = (False, False, False, False, True, False)
LONG_ENTRY = (True, False, False, False, False, False)
SHORT_ENTRY = (False, True, False, False, False, False)


def test_last_allowed_add_submits_and_next_add_blocked():
    stub, calls, _ = _bar_stub(long=True, signals=ADD_LONG, units=2)
    DonchianSma200RsiTurtleFlip.on_bar(stub, _market_bar(120.0, 110.0, 118.0))
    assert calls == [("enter", OrderSide.BUY, 118.0)] and stub._units == 3
    calls.clear()
    DonchianSma200RsiTurtleFlip.on_bar(stub, _market_bar(125.0, 115.0, 124.0))
    assert calls == [] and stub._units == 3


def test_rejected_add_does_not_consume_a_unit():
    stub, calls, _ = _bar_stub(long=True, signals=ADD_LONG, units=1)
    stub._enter = lambda side, price: calls.append(("enter", side, price)) and False
    DonchianSma200RsiTurtleFlip.on_bar(stub, _market_bar(120.0, 110.0, 118.0))
    assert stub._units == 1


def test_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, state = _bar_stub(short=True, signals=LONG_ENTRY, units=2)
    DonchianSma200RsiTurtleFlip.on_bar(stub, _market_bar(120.0, 110.0, 118.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 118.0) and stub._units == 0
    state["positions"] = []
    DonchianSma200RsiTurtleFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 118.0)
    assert stub._units == 1 and stub._trail_stop == pytest.approx(108.0)


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT_ENTRY)
    DonchianSma200RsiTurtleFlip.on_bar(stub, _market_bar(100.0, 90.0, 95.0))
    DonchianSma200RsiTurtleFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signals=SHORT_ENTRY)
    DonchianSma200RsiTurtleFlip.on_bar(stub2, _market_bar(100.0, 90.0, 95.0))
    state2["positions"] = []
    state2["pending"] = True
    DonchianSma200RsiTurtleFlip.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_trailing_stop_cancels_closes_reduce_only_and_latches():
    stub, calls, state = _bar_stub(long=True, signals=LONG_ENTRY, trail=95.0)
    DonchianSma200RsiTurtleFlip.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._units == 0 and stub._trail_stop is None
    calls.clear()
    state["positions"] = []
    state["pending"] = True
    DonchianSma200RsiTurtleFlip.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub.portfolio = SimpleNamespace(is_net_long=lambda i: False, is_net_short=lambda i: False)
    state["pending"] = False
    DonchianSma200RsiTurtleFlip.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 96.0)


def test_exit_channel_break_closes_reduce_only():
    stub, calls, _ = _bar_stub(short=True, signals=(False, False, False, True, False, False))
    DonchianSma200RsiTurtleFlip.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_average_entry_reads_strategy_open_position():
    stub, _, _ = _bar_stub(long=True, avg=123.5)
    assert stub._avg_px() == 123.5
    stub2, _, _ = _bar_stub()
    assert stub2._avg_px() is None


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DonchianSma200RsiTurtleFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"max_units": 4},
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5, "max_units": 1},
    {"rsi_oversold": 80.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DonchianSma200RsiTurtleFlip(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DonchianSma200RsiTurtleFlip(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    c = strategy.config
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.3)
    assert c.order_fraction * c.max_units <= c.max_total_exposure_fraction <= 1.0
    assert profile["shorting_required"] is True
    definitions = _manifest_checks(preset, manifest)
    assert definitions["atr_multiplier_stop"]["constraints"]["exclusive_minimum"] == 0


if __name__ == "__main__":
    unittest.main()
