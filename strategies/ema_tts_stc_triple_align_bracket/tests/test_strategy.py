import json
import unittest
from collections import deque
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_tts_stc_triple_align_bracket import (
    EmaTtsStcTripleAlignBracket,
    EmaTtsStcTripleAlignBracketConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 1:.2f}"),
        high=Price.from_str(f"{close + 5:.2f}"),
        low=Price.from_str(f"{close - 5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EmaTtsStcTripleAlignBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = EmaTtsStcTripleAlignBracket(config)
        self.assertEqual(strategy.config.ema_length, 200)

    def test_advance_synthetic_bars(self) -> None:
        config = EmaTtsStcTripleAlignBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            ema_length=10,
            tts_length=5,
            stc_length=5,
            stc_fast_length=3,
            stc_slow_length=5,
            warmup_days=30,
        )
        strategy = EmaTtsStcTripleAlignBracket(config)
        for i in range(60):
            strategy._advance(_bar(100.0 + (i % 9) * 0.5, i), trade=False)

    def test_bracket_stop_uses_prior_bar_lows(self) -> None:
        config = EmaTtsStcTripleAlignBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            profit_pct=0.1,
        )
        strategy = EmaTtsStcTripleAlignBracket(config)
        strategy._prev_lows.append(90.0)
        strategy._prev_lows.append(80.0)
        strategy._prev_lows.append(70.0)
        bar = Bar(
            bar_type=BAR_TYPE,
            open=Price.from_str("100.00"),
            high=Price.from_str("105.00"),
            low=Price.from_str("50.00"),
            close=Price.from_str("100.00"),
            volume=Quantity.from_int(1000),
            ts_event=1,
            ts_init=1,
        )
        strategy._set_brackets(bar, long=True, entry=100.0)
        self.assertAlmostEqual(strategy._stop_price, 79.984)
        self.assertAlmostEqual(strategy._take_profit_price, 120.016)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema_tts_stc_triple_align_bracket import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaTtsStcTripleAlignBracket
V3_CONFIG = strategy_module.EmaTtsStcTripleAlignBracketConfig
SIZING = V3_CLASS._qty
SLUG = "ema-tts-stc-triple-align-bracket"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = SIZING(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    capital = _preset()["strategy"]["initial_capital"]
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    order = cfg.initial_capital * cfg.max_equivalent_leverage
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    # At least one live order, and enough that one more order breaches the cap.
    existing = max(order, cap - order + 1.0)
    if kind == "position":
        kwargs = {"gross": existing}
    elif kind == "reservation":
        kwargs = {"reserved": existing}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"profit_pct": 0.005}, {"profit_pct": 100.0}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for block in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in block["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signal=0, stop=0.0, take=0.0,
              avg_px_open=100.0, record=True):
    calls = []
    state = {"long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, profit_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(avg_px_open=avg_px_open)]
                              if (state["long"] or state["short"]) and record else []),
        _exit_pending=False, _stop_price=stop, _take_profit_price=take,
        _prev_lows=deque(maxlen=2), _prev_highs=deque(maxlen=2),
        _advance=lambda bar, trade: signal,
        _has_pending=lambda: state["pending"],
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_bracket_hit", "_latch_exit", "_rebuild_brackets", "_set_brackets",
                 "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    def px(v):
        return SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=px(high), low=px(low), close=px(close))


def test_v3_entry_sets_bracket_only_after_submission():
    stub, calls, _ = _bar_stub(signal=1)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert stub._stop_price == pytest.approx(90.0)
    assert stub._take_profit_price == pytest.approx(110.0)
    stub2, calls2, _ = _bar_stub(signal=-1)
    stub2._enter = lambda side, price: False
    V3_CLASS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert stub2._stop_price == 0.0


def test_v3_bracket_stop_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(long=True, stop=90.0, take=110.0)
    V3_CLASS.on_bar(stub, _market_bar(105.0, 90.01, 95.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _market_bar(105.0, 90.0, 95.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    state["long"] = False
    state["pending"] = True
    stub._advance = lambda bar, trade: 1
    V3_CLASS.on_bar(stub, _market_bar(96.0, 94.0, 95.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    V3_CLASS.on_bar(stub, _market_bar(96.0, 94.0, 95.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 95.0)


def test_v3_short_bracket_stop():
    stub, calls, _ = _bar_stub(short=True, stop=110.0, take=90.0)
    V3_CLASS.on_bar(stub, _market_bar(109.99, 95.0, 100.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _market_bar(110.0, 95.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_restart_rebuilds_bracket_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    V3_CLASS.on_bar(stub, _market_bar(201.0, 181.0, 190.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(180.0)
    assert stub._take_profit_price == pytest.approx(220.0)
    V3_CLASS.on_bar(stub, _market_bar(201.0, 180.0, 190.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, record=False)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_no_entry_while_in_position_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal=1, stop=120.0, take=80.0)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, signal=1)
    V3_CLASS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


if __name__ == "__main__":
    unittest.main()
