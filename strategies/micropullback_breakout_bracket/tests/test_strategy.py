import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.micropullback_breakout_bracket import (
    MicropullbackBreakoutBracket,
    MicropullbackBreakoutBracketConfig,
)
from strategies.micropullback_breakout_bracket import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
STRATEGY_CLS = MicropullbackBreakoutBracket
SIZING = "_qty"


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MicropullbackBreakoutBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = MicropullbackBreakoutBracket(config)
        self.assertEqual(strategy.config.vol_lookback, 20)

    def test_advance_smoke(self):
        config = MicropullbackBreakoutBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = MicropullbackBreakoutBracket(config)
        bar_type = config.bar_type
        for i in range(30):
            px = 100.0 + i * 0.2
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{px:.2f}"),
                high=Price.from_str(f"{px + 2:.2f}"),
                low=Price.from_str(f"{px - 0.5:.2f}"),
                close=Price.from_str(f"{px + 1.5:.2f}"),
                volume=Quantity.from_str("50000"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            result = strategy._advance(bar, trade=True)
            if i >= 20:
                self.assertIsNotNone(result)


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


BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, long=False, pending=False, trigger=False, ref_high=100.0, pullback_low=95.0,
              stop=0.0, tp=0.0):
    calls = []
    book = {"long": long, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, reward_risk_ratio=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: book["long"]),
        _stop_price=stop, _take_profit_price=tp, _exit_pending=False,
        _wave_pullback_low=pullback_low,
        _advance=lambda bar, trade: {"trigger": trigger, "entry_ref_high": ref_high},
        _has_pending=lambda: book["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda entry, stop_px, take: calls.append(("enter", entry, stop_px, take)),
    )
    for name in ("_latch_exit", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, book


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_breakout_enters_with_pullback_stop_and_2r_target():
    stub, calls, _ = _bar_stub(trigger=True)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("enter", 100.0, 95.0, 110.0)]


def test_no_entry_while_order_pending():
    stub, calls, _ = _bar_stub(trigger=True, pending=True)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == []


def test_stop_hit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, stop=95.0, tp=110.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(99.0, 94.0, 96.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._stop_price == 0.0 and stub._take_profit_price == 0.0


def test_restart_without_bracket_state_latches_until_flat():
    stub, calls, book = _bar_stub(long=True, trigger=True)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    book["long"], book["pending"] = False, True
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    book["pending"] = False
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert stub._exit_pending is False and calls[-1][0] == "enter"


def test_sizing_rejection_does_not_record_brackets():
    stub = SimpleNamespace(_qty=lambda price: None, _stop_price=0.0, _take_profit_price=0.0)
    STRATEGY_CLS._enter(stub, 100.0, 95.0, 110.0)
    assert stub._stop_price == 0.0 and stub._take_profit_price == 0.0


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return MicropullbackBreakoutBracketConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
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
