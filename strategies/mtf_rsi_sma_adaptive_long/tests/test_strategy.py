import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.mtf_rsi_sma_adaptive_long import (
    MtfRsiSmaAdaptiveLong,
    MtfRsiSmaAdaptiveLongConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.2f}"),
        high=Price.from_str(f"{close + 15:.2f}"),
        low=Price.from_str(f"{close - 15:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MtfRsiSmaAdaptiveLongConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MtfRsiSmaAdaptiveLong(config)
        self.assertEqual(strategy.config.rsi_period, 18)

    def test_advance_synthetic_bars(self):
        config = MtfRsiSmaAdaptiveLongConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MtfRsiSmaAdaptiveLong(config)
        for i in range(60):
            strategy._advance(_bar(3000.0 + i * 2.0, i + 1), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _V3BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId  # noqa: E402

from strategies.mtf_rsi_sma_adaptive_long import MtfRsiSmaAdaptiveLong as _V3Cls, MtfRsiSmaAdaptiveLongConfig as _V3Cfg  # noqa: E402
from strategies.mtf_rsi_sma_adaptive_long import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
V3_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
V3_BAR = _V3BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
V3_OTHER_BAR = _V3BarType.from_str("HYPEUSDT-PERP.BINANCE-1-WEEK-LAST-EXTERNAL")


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
        result = _V3Cls._qty(stub, 100.0)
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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return _V3Cfg(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"atr_multiplier": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _V3Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _V3Cls(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["atr_multiplier"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _bar_stub(*, long=False, pending=False, signal=None, open_positions=None,
              stop=0.0, take_profit=0.0, atr_ready=True):
    calls = []
    state = {"positions": [SimpleNamespace(avg_px_open=100.0)] if long else []}
    if open_positions is not None:
        state["positions"] = open_positions
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, atr_multiplier=2.5, take_profit_atr_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _stop_price=stop, _take_profit_price=take_profit,
        _atr=SimpleNamespace(initialized=atr_ready, value=2.0),
        _advance=lambda bar, trade: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price, stop, tp: calls.append(("enter", side, price, stop, tp)),
    )
    for name in ("_bracket_hit", "_latch_exit", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(_V3Cls, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_entry_sets_atr_brackets():
    stub, calls, _ = _bar_stub(signal=(True, False))
    _V3Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0, pytest.approx(95.0), pytest.approx(100.25))]


def test_stop_hit_latches_reduce_only_close_without_entry():
    stub, calls, _ = _bar_stub(long=True, stop=95.0, take_profit=100.25, signal=(True, False))
    _V3Cls.on_bar(stub, _market_bar(100.2, 95.01, 99.0))
    assert calls == []
    _V3Cls.on_bar(stub, _market_bar(100.2, 95.0, 99.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_signal_exit_is_reduce_only():
    stub, calls, _ = _bar_stub(long=True, stop=95.0, take_profit=110.0, signal=(False, True))
    _V3Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is False


def test_restart_position_without_bracket_state_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, signal=(False, False))
    _V3Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=(True, False))
    stub._exit_pending = True
    _V3Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _V3Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1][:3] == ("enter", OrderSide.BUY, 100.0)


def test_no_add_while_long_or_pending():
    stub, calls, _ = _bar_stub(long=True, stop=95.0, take_profit=110.0, signal=(True, False))
    _V3Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []
    stub, calls, _ = _bar_stub(pending=True, signal=(True, False))
    _V3Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []
