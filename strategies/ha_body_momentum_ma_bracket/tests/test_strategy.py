import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ha_body_momentum_ma_bracket import HaBodyMomentumMaBracket, HaBodyMomentumMaBracketConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = HaBodyMomentumMaBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = HaBodyMomentumMaBracket(config)
        self.assertEqual(strategy.config.trend_ma_length, 200)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.ha_body_momentum_ma_bracket import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = HaBodyMomentumMaBracket._qty(stub, 100.0)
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
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    return HaBodyMomentumMaBracketConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = HaBodyMomentumMaBracket(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close), ts_event=0)


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None, config=None, **extra):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    cfg = {"instrument_id": INSTRUMENT, **_preset()["strategy"], **(config or {})}
    cfg["instrument_id"] = INSTRUMENT
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short,
                                  is_flat=lambda i: not (long or short)),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        **extra,
    )
    stub._v3_signals = signals
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        if hasattr(HaBodyMomentumMaBracket, name):
            setattr(stub, name, MethodType(getattr(HaBodyMomentumMaBracket, name), stub))
    return stub, calls, state


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True)
    stub._exit_pending = True
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False


def test_reversal_closes_first_and_opens_only_when_flat_without_pending():
    stub, calls, state = _stub(short=True, signals=_LONG)
    _on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert not [c for c in calls if c[0] == "enter"]
    # Still exposed: no entry.
    HaBodyMomentumMaBracket.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _stub(short=True, signals=_LONG)
    _on_bar(stub2, _market_bar(101.0, 99.5, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    HaBodyMomentumMaBracket.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]
    stub3, calls3, state3 = _stub(short=True, signals=_LONG)
    _on_bar(stub3, _market_bar(101.0, 99.5, 100.0))
    state3["positions"] = []
    HaBodyMomentumMaBracket.on_position_closed(stub3, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls3[-1] == ("enter", OrderSide.BUY, 100.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        HaBodyMomentumMaBracket(_config(**overrides))


_LONG = (True, False)
_SHORT = (False, True)
_HOLD_LONG = _HOLD_SHORT = (False, False)


def _stub(**kwargs):
    stub, calls, state = _bar_stub(**kwargs)
    stub._advance = lambda bar, trade: stub._v3_signals
    stub._average_entry = lambda: (float(state["positions"][0].avg_px_open)
                                   if state["positions"] else None)
    stub._stop_price = stub._take_profit_price = 0.0
    stub._bracket_hit = MethodType(HaBodyMomentumMaBracket._bracket_hit, stub)
    return stub, calls, state


def _on_bar(stub, bar):
    HaBodyMomentumMaBracket.on_bar(stub, bar)


def test_source_stop_on_close_cancels_closes_and_latches():
    cfg = _preset()["strategy"]
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, signals=_HOLD_LONG)
    _on_bar(stub, _market_bar(101.0, 90.0, 100.0 - cfg["stop_loss_pct"] + 0.01))
    assert calls == []
    _on_bar(stub, _market_bar(101.0, 90.0, 100.0 - cfg["stop_loss_pct"]))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_bracket_stop_and_take_profit_use_actual_average_entry():
    cfg = _preset()["strategy"]
    stub, calls, _ = _stub(short=True, avg_px_open=100.0, signals=_HOLD_SHORT)
    _on_bar(stub, _market_bar(120.0, 99.0, 100.0 + cfg["stop_loss_pct"]))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _stub(short=True, avg_px_open=100.0, signals=_HOLD_SHORT)
    _on_bar(stub2, _market_bar(101.0, 90.0, 100.0 - cfg["take_profit_pct"]))
    assert ("close", INSTRUMENT, True) in calls2


def test_restart_rebuilds_bracket_from_avg_px_open_or_closes_unrecorded_position():
    cfg = _preset()["strategy"]
    stub, calls, _ = _stub(long=True, avg_px_open=200.0, signals=_HOLD_LONG)
    _on_bar(stub, _market_bar(201.0, 150.0, 200.0 * (1 - cfg["stop_loss_pct"] / 100.0)))
    assert ("close", INSTRUMENT, True) in calls
    stub2, calls2, _ = _stub(long=True, open_positions=[])
    _on_bar(stub2, _market_bar(101.0, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls2


def test_flat_signal_opens_and_same_side_does_not_add():
    stub, calls, _ = _stub(signals=_SHORT)
    _on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    stub2, calls2, _ = _stub(long=True, signals=_LONG)
    _on_bar(stub2, _market_bar(101.0, 99.5, 100.0))
    assert calls2 == []


if __name__ == "__main__":
    unittest.main()
