import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_pivot_band_revert import DynamicPivotBandRevert, DynamicPivotBandRevertConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DynamicPivotBandRevertConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DynamicPivotBandRevert(config)
        self.assertEqual(strategy.config.pivot_length, 24)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dynamic_pivot_band_revert import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = DynamicPivotBandRevert
CONFIG_CLS = DynamicPivotBandRevertConfig
SIZE_METHOD = "_qty"
SLUG = "dynamic-pivot-band-revert"
LEGACY_NOTIONAL = 0.3
STOP_PARAM = "stop_loss_pct"
INVALID = [
    {"order_fraction": 0.5},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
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


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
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
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


SIGNAL_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _hour_bar(open_, high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)  # noqa: E731
    return SimpleNamespace(bar_type=SIGNAL_BAR, open=value(open_), high=value(high),
                           low=value(low), close=value(close))


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
              filter_passes=True, rising=False, falling=False):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    atr = lambda v: SimpleNamespace(initialized=True, value=v)  # noqa: E731
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(), _exit_pending=False,
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _advance=lambda bar, trade: calls.append(("advance",)),
        _has_pending=lambda: state["pending"],
        _bands_ready=True, _upper=110.0, _lower=90.0, _middle=100.0,
        _dti=SimpleNamespace(ready=True, signal_rising=lambda: rising, signal_falling=lambda: falling),
        _short_atr=atr(2.0 if filter_passes else 1.0), _long_atr=atr(1.5),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _orders(calls):
    return [c for c in calls if c[0] != "advance"]


def test_lower_band_bounce_enters_long_through_sizing_path():
    stub, calls, _ = _bar_stub(rising=True)
    Strategy.on_bar(stub, _hour_bar(95.0, 96.0, 89.0, 91.0))
    assert _orders(calls) == [("enter", OrderSide.BUY, 91.0)]


def test_upper_band_rejection_enters_short_through_sizing_path():
    stub, calls, _ = _bar_stub(falling=True)
    Strategy.on_bar(stub, _hour_bar(105.0, 111.0, 104.0, 109.0))
    assert _orders(calls) == [("enter", OrderSide.SELL, 109.0)]


def test_long_stop_uses_actual_average_entry_even_when_filter_fails():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, filter_passes=False)
    Strategy.on_bar(stub, _hour_bar(96.0, 97.0, 95.01, 96.0))
    assert _orders(calls) == []
    Strategy.on_bar(stub, _hour_bar(96.0, 97.0, 95.0, 96.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, filter_passes=False)
    Strategy.on_bar(stub, _hour_bar(104.0, 104.99, 103.0, 104.0))
    assert _orders(calls) == []
    Strategy.on_bar(stub, _hour_bar(104.0, 105.0, 103.0, 104.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _hour_bar(99.0, 99.5, 98.5, 99.0))
    assert ("close", INSTRUMENT, True) in calls


def test_middle_band_take_profit_is_reduce_only_and_position_does_not_add():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=99.0, rising=True)
    Strategy.on_bar(stub, _hour_bar(99.0, 100.5, 98.9, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(long=True, avg_px_open=91.0, rising=True)
    Strategy.on_bar(stub2, _hour_bar(95.0, 96.0, 89.0, 91.0))
    assert _orders(calls2) == []


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, rising=True)
    stub._exit_pending = True
    Strategy.on_bar(stub, _hour_bar(95.0, 96.0, 89.0, 91.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Strategy.on_bar(stub, _hour_bar(95.0, 96.0, 89.0, 91.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 91.0)


def test_discovery_resolves_package():
    descriptor = resolve_strategy(
        "dynamic_pivot_band_revert", strategies_root=Path(__file__).resolve().parents[2],
    )
    assert descriptor.strategy_cls is DynamicPivotBandRevert


if __name__ == "__main__":
    unittest.main()
