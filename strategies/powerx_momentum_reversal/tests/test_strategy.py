import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.powerx_momentum_reversal import (
    PowerXMomentumReversal,
    PowerXMomentumReversalConfig,
)
from strategies.powerx_momentum_reversal.strategy import _PowerXIndicators, _Signal


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 5.0:.2f}"),
        low=Price.from_str(f"{close - 5.0:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = PowerXMomentumReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            allow_longs=True,
            allow_shorts=True,
            stop_loss_multiple=1.5,
            profit_target_multiple=3.0,
            initial_capital=50000.0,
            entry_offset=0.01,
            warmup_days=4,
        )
        strategy = PowerXMomentumReversal(config)
        self.assertEqual(float(strategy.config.stop_loss_multiple), 1.5)
        self.assertEqual(float(strategy.config.profit_target_multiple), 3.0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        config_values = dict(strategy)
        config_values["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        config_values["bar_type"] = BarType.from_str(strategy["bar_type"])
        PowerXMomentumReversalConfig(
            **config_values,
        )

    def test_signal_transition_rules(self):
        self.assertTrue(_Signal("green", "black", 10.0).long_entry)
        self.assertFalse(_Signal("green", "green", 10.0).long_entry)
        self.assertTrue(_Signal("red", "green", 10.0).short_entry)
        self.assertFalse(_Signal("black", "red", 10.0).short_entry)

    def test_indicators_produce_green_then_red_transition(self):
        indicators = _PowerXIndicators()
        signals = []
        prices = [100.0 + i * i * 0.1 for i in range(60)] + [460.0 - i * i * 0.2 for i in range(60)]
        for price in prices:
            signal = indicators.update(price + 3.0, price - 3.0, price)
            if signal is not None:
                signals.append(signal)
        self.assertTrue(any(signal.color == "green" for signal in signals))
        self.assertTrue(any(signal.short_entry for signal in signals))

    def test_strategy_advances_completed_bars(self):
        config = PowerXMomentumReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = PowerXMomentumReversal(config)
        last_signal = None
        for i in range(50):
            last_signal = strategy._advance(_bar(50000.0 + i * 10.0, i + 1))
        self.assertIsNotNone(last_signal)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402,F401
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _OrderSide  # noqa: E402,F401
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.powerx_momentum_reversal import strategy as strategy_module  # noqa: E402
from strategies.powerx_momentum_reversal.strategy import PowerXMomentumReversal as _V3Strategy  # noqa: E402
from strategies.powerx_momentum_reversal.strategy import PowerXMomentumReversalConfig as _V3Config  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = _V3Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _V3Config(**cfg)


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _V3Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.001503)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.01}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_multiple": 0.05}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _V3Strategy(_v3_config(**overrides))


INSTRUMENT_ID = _InstrumentId.from_str(_preset()["strategy"]["instrument_id"])
BAR = _BarType.from_str(_preset()["strategy"]["bar_type"])


def _market_bar(high, low):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low))


def _bar_stub(*, long=False, short=False, pending=False, signal=None, stop=0.0, target=0.0):
    calls = []
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT_ID, allow_longs=True, allow_shorts=True,
                               entry_offset=0.01, stop_loss_multiple=1.0, profit_target_multiple=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        _exit_pending=False, _pending_side=None, _stop_price=stop, _take_profit_price=target,
        _advance=lambda bar: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, entry: calls.append(("enter", side, round(entry, 2))),
    )
    for name in ("_latch_exit", "_brackets_hit", "_clear_brackets", "_set_brackets", "_cancel_entry"):
        setattr(stub, name, MethodType(getattr(_V3Strategy, name), stub))
    return stub, calls


GREEN = strategy_module._Signal("green", "black", 2.0)
HOLD_GREEN = strategy_module._Signal("green", "green", 2.0)


def test_v3_green_transition_submits_sized_stop_limit_entry_with_adr_bracket():
    stub, calls = _bar_stub(signal=GREEN)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert calls == [("enter", _OrderSide.BUY, 101.01)]
    assert (stub._stop_price, stub._take_profit_price) == (99.0, 105.0)


def test_v3_bracket_stop_hit_latches_reduce_only_close():
    stub, calls = _bar_stub(long=True, signal=HOLD_GREEN, stop=99.0, target=105.0)
    _V3Strategy.on_bar(stub, _market_bar(100.5, 99.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0


def test_v3_restart_without_bracket_state_closes_through_latch():
    stub, calls = _bar_stub(short=True, signal=None)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]
    assert stub._exit_pending is True


def test_v3_protected_position_is_held_inside_bracket():
    stub, calls = _bar_stub(long=True, signal=HOLD_GREEN, stop=95.0, target=110.0)
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert calls == []


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls = _bar_stub(pending=True, signal=GREEN)
    stub._exit_pending = True
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _V3Strategy.on_bar(stub, _market_bar(101.0, 99.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _OrderSide.BUY, 101.01)


if __name__ == "__main__":
    unittest.main()
