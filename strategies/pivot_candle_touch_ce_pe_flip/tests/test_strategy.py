import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.pivot_candle_touch_ce_pe_flip import (
    PivotCandleTouchCePeFlip,
    PivotCandleTouchCePeFlipConfig,
)


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.daily_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = PivotCandleTouchCePeFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            mvwap_length=5,
            min_body_pct=0.0001,
        )
        self.strategy = PivotCandleTouchCePeFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.min_body_pct, 0.0001)

    def test_advance_numeric_path(self) -> None:
        daily = _bar(self.daily_type, 60000, 62000, 58000, 61000, 0)
        self.strategy._pivots.update(
            daily.high.as_double(),
            daily.low.as_double(),
            daily.close.as_double(),
        )
        close = 61000.0
        for index in range(30):
            close += 100.0
            bar = _bar(self.bar_type, close - 200, close + 300, close - 400, close, index + 1)
            result = self.strategy._advance(bar, trade=False)
            if index >= 24:
                self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.pivot_candle_touch_ce_pe_flip import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]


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
        result = PivotCandleTouchCePeFlip._qty(stub, 100.0)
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
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return PivotCandleTouchCePeFlipConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = PivotCandleTouchCePeFlip(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.001}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        PivotCandleTouchCePeFlip(_config(**overrides))


INSTRUMENT = "BTCUSDT-PERP.BINANCE"


class _Px:
    def __init__(self, value):
        self._value = value

    def as_double(self):
        return self._value


def _mbar(bar_type, high, low, close, open_=None, ts=0, volume=10.0):
    return SimpleNamespace(bar_type=bar_type, ts_event=ts, ts_init=ts,
                           open=_Px(close if open_ is None else open_), high=_Px(high),
                           low=_Px(low), close=_Px(close), volume=_Px(volume))


def test_every_self_method_call_resolves():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
              and n.func.value.id == "self"}
    assert called and not [name for name in called if not hasattr(PivotCandleTouchCePeFlip, name)]

BAR = BarType.from_str(f"{INSTRUMENT}-1-DAY-LAST-EXTERNAL")


def _stub(*, long=False, short=False, pending=False, signals=None, entry=100.0):
    calls = []
    state = {"positions": [object()] if (long or short) else []}
    stub = SimpleNamespace(
        signal_bar_type=BAR, daily_bar_type=None, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: signals,
        _strategy_entry=lambda: entry,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_open"):
        setattr(stub, name, MethodType(getattr(PivotCandleTouchCePeFlip, name), stub))
    return stub, calls, state


def test_stop_from_average_fill_latches_reduce_only_close():
    stub, calls, _ = _stub(long=True)
    PivotCandleTouchCePeFlip.on_bar(stub, _mbar(BAR, 100.0, 90.01, 95.0))
    assert calls == []
    PivotCandleTouchCePeFlip.on_bar(stub, _mbar(BAR, 100.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_uses_bar_high():
    stub, calls, _ = _stub(short=True)
    PivotCandleTouchCePeFlip.on_bar(stub, _mbar(BAR, 109.99, 99.0, 100.0))
    assert calls == []
    PivotCandleTouchCePeFlip.on_bar(stub, _mbar(BAR, 110.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_position_without_strategy_record_closes_through_latch():
    stub, calls, _ = _stub(long=True, entry=None)
    PivotCandleTouchCePeFlip.on_bar(stub, _mbar(BAR, 101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(long=True, signals=(False, True))
    PivotCandleTouchCePeFlip.on_bar(stub, _mbar(BAR, 101.0, 99.5, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    PivotCandleTouchCePeFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    state["positions"] = []
    stub._deferred_entry = (OrderSide.SELL, 100.5)
    PivotCandleTouchCePeFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.5)


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    PivotCandleTouchCePeFlip.on_bar(stub, _mbar(BAR, 101.0, 99.5, 100.5))
    assert stub._exit_pending is True and calls == [("cancel", INSTRUMENT)]
    stub._has_pending = lambda: False
    PivotCandleTouchCePeFlip.on_bar(stub, _mbar(BAR, 101.0, 99.5, 100.5))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.5)
