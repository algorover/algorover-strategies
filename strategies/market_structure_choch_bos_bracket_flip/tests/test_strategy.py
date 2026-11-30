import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.market_structure_choch_bos_bracket_flip import (
    MarketStructureChochBosBracketFlip,
    MarketStructureChochBosBracketFlipConfig,
)
from strategies.market_structure_choch_bos_bracket_flip import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
S = MarketStructureChochBosBracketFlip

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int, *, volume: float = 1000.0) -> Bar:
    ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 200:.2f}"),
        low=Price.from_str(f"{close - 200:.2f}"),
        close=px,
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MarketStructureChochBosBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(
            MarketStructureChochBosBracketFlip(config).config.choch_period,
            50,
        )

    def test_advance_smoke(self):
        strategy = MarketStructureChochBosBracketFlip(
            MarketStructureChochBosBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        for i in range(80):
            strategy._advance(_bar(50000.0 + i * 50.0, i, volume=1000.0 + i), trade=False)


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
        result = S._qty(stub, 100.0)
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
    assert event["strategy_slug"] == "market-structure-choch-bos-bracket-flip"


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


def _bar_stub(*, long=False, short=False, pending=False, signal=None, atr=10.0,
              avg_px_open=100.0, open_positions=None, stop=0.0, tp=0.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    signals = None if signal is None else {
        "atr": atr, "long_entry": signal == "long", "short_entry": signal == "short"}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR_TYPE, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, atr_multiplier_sl=2.0,
                               atr_multiplier_tp=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _stop_price=stop, _take_profit_price=tp,
        _atr=SimpleNamespace(value=atr),
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price, atr_val: calls.append(("enter", side, price, atr_val)),
    )
    for name in ("_latch_exit", "_is_flat", "_restore_brackets", "_arm_brackets", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR_TYPE, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal="long", stop=130.0, tp=70.0)
    S.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0, 10.0)
    state["positions"] = []
    S.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0, 10.0)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal="long", stop=130.0, tp=70.0)
    S.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    S.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signal="long", stop=130.0, tp=70.0)
    S.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    S.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_bracket_stop_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, signal="short", stop=80.0, tp=130.0)
    S.on_bar(stub, _market_bar(101.0, 80.0, 85.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_bracket_stop_and_take_profit():
    stub, calls, _ = _bar_stub(short=True, stop=120.0, tp=70.0)
    S.on_bar(stub, _market_bar(119.9, 71.0, 100.0))
    assert calls == []
    S.on_bar(stub, _market_bar(120.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_rebuilds_brackets_from_avg_px_open_and_current_atr():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0, atr=10.0)
    S.on_bar(stub, _market_bar(201.0, 190.0, 195.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(180.0)
    assert stub._take_profit_price == pytest.approx(230.0)
    S.on_bar(stub, _market_bar(199.0, 180.0, 185.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


@pytest.mark.parametrize("kwargs", [{"open_positions": []}, {"atr": None}])
def test_restart_without_rebuildable_brackets_latch_closes(kwargs):
    stub, calls, _ = _bar_stub(long=True, **kwargs)
    S.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal="long")
    stub._exit_pending = True
    S.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    S.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0, 10.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signal="long", stop=80.0, tp=130.0)
    S.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_brackets_armed_only_when_entry_submitted():
    stub = SimpleNamespace(config=SimpleNamespace(instrument_id=INSTRUMENT, atr_multiplier_sl=2.0,
                                                  atr_multiplier_tp=3.0),
                           _stop_price=0.0, _take_profit_price=0.0, _qty=lambda price: None)
    stub._arm_brackets = MethodType(S._arm_brackets, stub)
    S._enter(stub, OrderSide.BUY, 100.0, 10.0)
    assert stub._stop_price == 0.0 and stub._take_profit_price == 0.0


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return MarketStructureChochBosBracketFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"atr_multiplier_sl": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = S(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["atr_multiplier_sl"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


if __name__ == "__main__":
    unittest.main()
