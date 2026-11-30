import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.hull_qqe_vo_swing_bracket import (
    HullQqeVoSwingBracket,
    HullQqeVoSwingBracketConfig,
)
from strategies.hull_qqe_vo_swing_bracket import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.2f}"),
        high=Price.from_str(f"{close + 20:.2f}"),
        low=Price.from_str(f"{close - 20:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("500.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = HullQqeVoSwingBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = HullQqeVoSwingBracket(config)
        self.assertEqual(strategy.config.hull_length, 60)

    def test_advance_synthetic_bars(self):
        config = HullQqeVoSwingBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = HullQqeVoSwingBracket(config)
        price = 50000.0
        for i in range(220):
            price += (i % 9 - 4) * 25.0
            strategy._advance(_bar(price, i + 1), trade=False)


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
        result = HullQqeVoSwingBracket._qty(stub, 100.0)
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
    assert one == pytest.approx(100000.0 * 1.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "hull-qqe-vo-swing-bracket"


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


ENTRY_LONG = {"long_entry": True, "short_entry": False, "swing_high": 110.0, "swing_low": 95.0}
ENTRY_SHORT = {"long_entry": False, "short_entry": True, "swing_high": 105.0, "swing_low": 90.0}
NO_SIGNAL = {"long_entry": False, "short_entry": False, "swing_high": 110.0, "swing_low": 90.0}


def _bar_stub(*, long=False, short=False, pending=False, state=NO_SIGNAL, avg_px_open=100.0,
              open_positions=None, risk_long=None, risk_short=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    box = {"positions": positions if open_positions is None else open_positions,
           "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, risk_reward_ratio=1.5),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: box["positions"]),
        _exit_pending=False, _risk_long=risk_long, _risk_short=risk_short,
        _stop_price=None, _take_profit_price=None,
        _advance=lambda bar, trade: state,
        _has_pending=lambda: box["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_bracket_hit", "_latch_exit", "_avg_entry", "_clear_bracket"):
        setattr(stub, name, MethodType(getattr(HullQqeVoSwingBracket, name), stub))
    return stub, calls, box


def _market_bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=BAR, open=value(close), high=value(high), low=value(low),
                           close=value(close))


EXIT = [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_flat_signal_enters_through_sizing_path_and_records_swing_risk():
    stub, calls, _ = _bar_stub(state=ENTRY_LONG)
    HullQqeVoSwingBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert stub._risk_long == pytest.approx(0.05)
    short, short_calls, _ = _bar_stub(state=ENTRY_SHORT)
    HullQqeVoSwingBracket.on_bar(short, _market_bar(101.0, 99.0, 100.0))
    assert short_calls == [("enter", OrderSide.SELL, 100.0)]


def test_no_entry_while_in_position_or_pending():
    stub, calls, _ = _bar_stub(long=True, risk_long=0.05, state=ENTRY_SHORT)
    HullQqeVoSwingBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, state=ENTRY_LONG)
    HullQqeVoSwingBracket.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def test_long_bracket_anchored_on_average_entry():
    stub, calls, _ = _bar_stub(long=True, risk_long=0.05, avg_px_open=100.0)
    HullQqeVoSwingBracket.on_bar(stub, _market_bar(107.0, 95.5, 100.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(95.0)
    assert stub._take_profit_price == pytest.approx(107.5)
    HullQqeVoSwingBracket.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == EXIT and stub._exit_pending is True and stub._risk_long is None
    target, target_calls, _ = _bar_stub(long=True, risk_long=0.05, avg_px_open=100.0)
    HullQqeVoSwingBracket.on_bar(target, _market_bar(107.5, 100.0, 107.0))
    assert target_calls == EXIT


def test_short_bracket_anchored_on_average_entry():
    stub, calls, _ = _bar_stub(short=True, risk_short=0.05, avg_px_open=100.0)
    HullQqeVoSwingBracket.on_bar(stub, _market_bar(104.9, 92.6, 100.0))
    assert calls == []
    HullQqeVoSwingBracket.on_bar(stub, _market_bar(105.0, 99.0, 104.0))
    assert calls == EXIT


def test_bracket_checked_before_indicator_warmup():
    stub, calls, _ = _bar_stub(long=True, risk_long=0.05, state=None)
    HullQqeVoSwingBracket.on_bar(stub, _market_bar(101.0, 94.0, 95.0))
    assert calls == EXIT


def test_restart_without_recorded_swing_risk_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, state=None)
    HullQqeVoSwingBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == EXIT and stub._exit_pending is True


def test_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(short=True, risk_short=0.05, open_positions=[])
    HullQqeVoSwingBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == EXIT


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, box = _bar_stub(pending=True, state=ENTRY_LONG)
    stub._exit_pending = True
    HullQqeVoSwingBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and calls == [("cancel", INSTRUMENT)]
    box["pending"] = False
    HullQqeVoSwingBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return HullQqeVoSwingBracketConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        HullQqeVoSwingBracket(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = HullQqeVoSwingBracket(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert profile["shorting_required"] is True
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


if __name__ == "__main__":
    unittest.main()
