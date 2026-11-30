import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.gbs_5ma_band_pattern_flip import Gbs5maBandPatternFlip, Gbs5maBandPatternFlipConfig


def _bar(
    bar_type: BarType,
    *,
    open_: float,
    high: float,
    low: float,
    close: float,
    ts: int,
) -> Bar:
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
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
        self.config = Gbs5maBandPatternFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            band_length=5,
        )
        self.strategy = Gbs5maBandPatternFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.band_length, 5)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(30):
            close += 5.0
            result = self.strategy._advance(
                _bar(
                    self.bar_type,
                    open_=close - 2.0,
                    high=close + 3.0,
                    low=close - 4.0,
                    close=close,
                    ts=index,
                ),
                trade=False,
            )
            self.assertEqual(len(result), 5)
        result = self.strategy._advance(
            _bar(
                self.bar_type,
                open_=close - 2.0,
                high=close + 3.0,
                low=close - 4.0,
                close=close + 1.0,
                ts=30,
            ),
            trade=True,
        )
        self.assertEqual(len(result), 5)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.gbs_5ma_band_pattern_flip import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.Gbs5maBandPatternFlip
V3_CONFIG = strategy_module.Gbs5maBandPatternFlipConfig
SIZING = V3_CLASS._qty
SLUG = "gbs-5ma-band-pattern-flip"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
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

V3_BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
V3_NO_SIGNAL = (False, False, False, False, True)
V3_LONG_SIGNAL = (True, False, False, False, True)
V3_SHORT_SIGNAL = (False, True, False, False, True)


def V3_PATCH(stub, signals, calls):
    stub._advance = lambda bar, trade: signals


def test_v3_band_exit_then_entry_same_bar_defers_entry():
    stub, calls, live = _v3_stub(long=True, signals=(False, True, True, False, True))
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    live["long"] = False
    V3_CLASS.on_position_closed(stub, _v3_closed())
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_v3_band_exit_runs_with_pending_orders_without_entry():
    stub, calls, live = _v3_stub(long=True, pending=True, signals=(False, True, True, False, True))
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)] and stub._deferred_entry is None


V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _v3_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close))


def _v3_stub(*, long=False, short=False, pending=False, signals=None, avg_px_open=100.0,
             record=True):
    calls = []
    live = {"long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: live["long"],
                                  is_net_short=lambda i: live["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(avg_px_open=avg_px_open)]
                              if (live["long"] or live["short"]) and record else []),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    V3_PATCH(stub, signals, calls)
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, live


def _v3_closed():
    return SimpleNamespace(instrument_id=V3_INSTRUMENT)


def test_v3_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, live = _v3_stub(short=True, signals=V3_LONG_SIGNAL)
    V3_CLASS.on_bar(stub, _v3_bar(102.0, 98.0, 101.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    V3_CLASS.on_position_closed(stub, _v3_closed())
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub, calls, live = _v3_stub(short=True, signals=V3_LONG_SIGNAL)
    V3_CLASS.on_bar(stub, _v3_bar(102.0, 98.0, 101.0))
    live["short"] = False
    live["pending"] = True
    V3_CLASS.on_position_closed(stub, _v3_closed())
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    stub, calls, live = _v3_stub(short=True, signals=V3_LONG_SIGNAL)
    V3_CLASS.on_bar(stub, _v3_bar(102.0, 98.0, 101.0))
    live["short"] = False
    V3_CLASS.on_position_closed(stub, _v3_closed())
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_v3_stop_loss_boundaries_scaled_and_latched():
    stub, calls, _ = _v3_stub(long=True, signals=V3_NO_SIGNAL)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 90.01, 95.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    stub, calls, _ = _v3_stub(short=True, signals=V3_NO_SIGNAL)
    V3_CLASS.on_bar(stub, _v3_bar(109.99, 99.0, 105.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _v3_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_restart_without_state_rebuilds_stop_from_average_fill():
    stub, calls, _ = _v3_stub(short=True, signals=V3_NO_SIGNAL, avg_px_open=200.0)
    V3_CLASS.on_bar(stub, _v3_bar(219.99, 199.0, 210.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _v3_bar(220.0, 199.0, 210.0))
    assert ("close", V3_INSTRUMENT, True) in calls


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _v3_stub(long=True, signals=V3_NO_SIGNAL, record=False)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_stop_exit_latches_and_never_reverses_on_that_bar():
    stub, calls, live = _v3_stub(long=True, signals=V3_SHORT_SIGNAL)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 80.0, 85.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry is None
    live["long"] = False
    live["pending"] = True
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)


if __name__ == "__main__":
    unittest.main()
