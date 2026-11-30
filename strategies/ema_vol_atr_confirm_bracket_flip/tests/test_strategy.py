import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_vol_atr_confirm_bracket_flip import (
    EmaVolAtrConfirmBracketFlip,
    EmaVolAtrConfirmBracketFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(i: int, close: float, volume: float = 100.0) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 50:.2f}"),
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.2f}"),
        ts_event=i,
        ts_init=i,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EmaVolAtrConfirmBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(config.ema_length, 50)

    def test_advance_smoke(self) -> None:
        config = EmaVolAtrConfirmBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = EmaVolAtrConfirmBracketFlip(config)
        n_bars = min(3000, config.warmup_days * 1)
        price = 50000.0
        for i in range(n_bars):
            price += (i % 5 - 2) * 200.0
            result = strategy._advance(_bar(i, price, volume=100.0 + i), trade=False)
            self.assertIsInstance(result, tuple)
            self.assertEqual(len(result), 2)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema_vol_atr_confirm_bracket_flip import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaVolAtrConfirmBracketFlip
V3_CONFIG = strategy_module.EmaVolAtrConfirmBracketFlipConfig
SIZING = V3_CLASS._qty
SLUG = "ema-vol-atr-confirm-bracket-flip"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3}])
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
from nautilus_trader.model.enums import OrderSide

V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              armed=True, stop=90.0, target=115.0, sized=True):
    calls = []
    live = {"long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, atr_sl_mult=2.0, atr_tp_mult=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: live["long"],
                                  is_net_short=lambda i: live["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [object()]
                              if live["long"] or live["short"] else []),
        _atr=SimpleNamespace(value=5.0),
        _exit_pending=False, _deferred_entry=None, _bracket_armed=armed,
        _stop_price=stop, _take_profit_price=target,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: live["pending"],
        _enter=lambda side, price: calls.append(("enter", side, price)) or sized,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_bracket_hit", "_latch_exit", "_is_flat", "_open"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, live


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_v3_entry_arms_bracket_from_signal_close():
    stub, calls, _ = _bar_stub(signals=(True, False), armed=False, stop=0.0, target=0.0)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert (stub._stop_price, stub._take_profit_price, stub._bracket_armed) == (90.0, 115.0, True)
    stub, calls, _ = _bar_stub(signals=(False, True), armed=False, sized=False)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._bracket_armed is False  # sizing rejected, nothing to protect


def test_v3_flip_closes_first_and_opens_only_after_flat():
    stub, calls, live = _bar_stub(short=True, signals=(True, False), stop=120.0, target=80.0)
    V3_CLASS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub, calls, live = _bar_stub(short=True, signals=(True, False), stop=120.0, target=80.0)
    V3_CLASS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    live["short"] = False
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._stop_price == 91.0 and stub._take_profit_price == 116.0


def test_v3_bracket_stop_latches_and_blocks_entry():
    stub, calls, _ = _bar_stub(long=True)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub, calls, _ = _bar_stub(short=True, signals=(True, False), stop=110.0, target=85.0)
    V3_CLASS.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_restart_position_without_bracket_is_closed_by_latch():
    stub, calls, _ = _bar_stub(long=True, armed=False)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, live = _bar_stub(long=True)
    V3_CLASS.on_bar(stub, _market_bar(120.0, 99.0, 118.0))
    live["long"] = False
    live["pending"] = True
    stub._advance = lambda bar, trade: (False, True)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_v3_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
