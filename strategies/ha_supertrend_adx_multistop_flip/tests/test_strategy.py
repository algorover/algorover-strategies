import unittest
from collections import deque

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ha_supertrend_adx_multistop_flip import HaSupertrendAdxMultistopFlip
from strategies.ha_supertrend_adx_multistop_flip import HaSupertrendAdxMultistopFlipConfig

BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int, *, spread: float = 100.0) -> Bar:
    ts = index * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = HaSupertrendAdxMultistopFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HaSupertrendAdxMultistopFlip(config)
        self.assertTrue(strategy.config.use_trailing_stop)

    def test_advance_synthetic_bars(self):
        config = HaSupertrendAdxMultistopFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HaSupertrendAdxMultistopFlip(config)
        price = 3000.0
        for i in range(80):
            price += 40.0 if i % 4 < 2 else -20.0
            strategy._advance(_bar(price, i + 1, spread=5.0), trade=False)
        result = strategy._advance(_bar(price, 81, spread=5.0), trade=True)
        self.assertIsNotNone(result)
        self.assertIn("long_entry", result)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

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


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return SimpleNamespace(bar_type=BAR, high=_price(high), low=_price(low), close=_price(close),
                           open=_price(close if open_ is None else open_))


def _orders(calls):
    return [c for c in calls if c[0] not in ("advance",)]


def _preset_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_preset_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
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


from strategies.ha_supertrend_adx_multistop_flip import strategy as strategy_module

STRATEGY_CLS = HaSupertrendAdxMultistopFlip
CONFIG_CLS = HaSupertrendAdxMultistopFlipConfig
SIZING = "_qty"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
LEGACY_NOTIONAL = 0.3
STOP_PARAMS = ("safety_net_pct", "trail_atr_multiplier")
NO_STATE = {"long_entry": False, "short_entry": False, "exit_long": False, "exit_short": False,
            "atr": 2.0, "swing_low": None, "swing_high": None}


def _bar_stub(*, long=False, short=False, pending=False, state_over=None, avg_px_open=100.0,
              open_positions=None, stops=None, **cfg):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    st = {"positions": positions if open_positions is None else open_positions,
          "long": long, "short": short, "pending": pending}
    config = {**_preset()["strategy"], "instrument_id": INSTRUMENT, **cfg}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(**config),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"],
                                  is_net_short=lambda i: st["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _trail_stop=None, _swing_stop=None, _safety_stop=None,
        _highest_since_entry=None, _lowest_since_entry=None,
        _atr=SimpleNamespace(initialized=True, value=2.0),
        _lows=deque([95.0, 96.0, 97.0], maxlen=3), _highs=deque([103.0, 104.0, 105.0], maxlen=3),
        _advance=lambda bar, trade: {**NO_STATE, **(state_over or {})},
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _qty=lambda price: calls.append(("size", price)) or 1.0,
        submit_order=lambda order: calls.append(("submit", order.side)),
        order_factory=SimpleNamespace(market=lambda instrument_id, order_side, quantity:
                                      SimpleNamespace(side=order_side)),
    )
    for key, value in (stops or {}).items():
        setattr(stub, key, value)
    for name in ("_restore_stops", "_arm_stops", "_clear_stops", "_close_position", "_stop_exit",
                 "_flip", "_latch_exit", "_is_flat", "_enter"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, st


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, st = _bar_stub(short=True, state_over={"long_entry": True},
                                stops={"_safety_stop": 120.0})
    STRATEGY_CLS.on_bar(stub, _market_bar(102.0, 98.0, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry[0] == OrderSide.BUY
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "submit"]
    stub._deferred_entry = (OrderSide.BUY, 100.0, 102.0, 98.0)
    st["positions"] = []
    st["short"] = False
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-2:] == [("size", 100.0), ("submit", OrderSide.BUY)]
    assert stub._safety_stop == pytest.approx(95.0) and stub._trail_stop == pytest.approx(96.0)


def test_flat_signal_enters_and_arms_stops():
    stub, calls, _ = _bar_stub(state_over={"short_entry": True})
    STRATEGY_CLS.on_bar(stub, _market_bar(102.0, 98.0, 100.0))
    assert _orders(calls) == [("size", 100.0), ("submit", OrderSide.SELL)]
    assert stub._safety_stop == pytest.approx(105.0) and stub._trail_stop == pytest.approx(104.0)


def test_signal_exit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, state_over={"exit_long": True},
                               stops={"_safety_stop": 95.0, "_trail_stop": 90.0})
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]


def test_insurance_stop_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True, stops={"_safety_stop": 95.0, "_trail_stop": 90.0})
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 95.01, 96.0))
    assert _orders(calls) == []
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._safety_stop is None


def test_trailing_stop_short_latches():
    stub, calls, _ = _bar_stub(short=True, stops={"_safety_stop": 200.0, "_trail_stop": 104.0})
    STRATEGY_CLS.on_bar(stub, _market_bar(104.0, 99.0, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_rebuilds_stops_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(201.0, 197.0, 200.0))
    assert _orders(calls) == []
    assert stub._safety_stop == pytest.approx(190.0) and stub._trail_stop == pytest.approx(196.0)


def test_restart_without_rebuildable_stop_or_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls, _ = _bar_stub(long=True, use_safety_net_stop=False)
    stub._atr = SimpleNamespace(initialized=False, value=0.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, st = _bar_stub(pending=True, state_over={"long_entry": True})
    stub._exit_pending = True
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    st["pending"] = False
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and ("submit", OrderSide.BUY) in calls


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"safety_net_pct": 0.05},
    {"safety_net_pct": 100.0},
    {"trail_atr_multiplier": 0.05},
    {"use_safety_net_stop": False, "use_trailing_stop": False, "use_swing_stop": False},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_preset_config(**overrides))
