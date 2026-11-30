import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma_rsi_macd_volume_atr_trail_flip import (
    SmaRsiMacdVolumeAtrTrailFlip,
    SmaRsiMacdVolumeAtrTrailFlipConfig,
)


def _bar(
    bar_type: BarType,
    high: float,
    low: float,
    close: float,
    ts: int,
    volume: float = 1000.0,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = SmaRsiMacdVolumeAtrTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            sma_fast_length=5,
            sma_slow_length=10,
            rsi_length=5,
            macd_fast_length=5,
            macd_slow_length=8,
            macd_signal_length=3,
            volume_ma_length=5,
            atr_length=5,
        )
        self.strategy = SmaRsiMacdVolumeAtrTrailFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.trail_atr_mult, 1.5)

    def test_advance_numeric_path(self) -> None:
        close = 45000.0
        for index in range(50):
            close += 400.0 if index % 2 else -150.0
            bar = _bar(
                self.bar_type,
                high=close + 600.0,
                low=close - 600.0,
                close=close,
                ts=index,
                volume=2000.0 + index * 10.0,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 40:
                self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402
from nautilus_trader.model.objects import Quantity  # noqa: E402

from strategies.sma_rsi_macd_volume_atr_trail_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.SmaRsiMacdVolumeAtrTrailFlip
V3_CONFIG = strategy_module.SmaRsiMacdVolumeAtrTrailFlipConfig


def _v3_preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _v3_manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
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
        result = V3_CLASS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "sma-rsi-macd-volume-atr-trail-flip" == _v3_manifest()["slug"]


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4}, {"max_total_exposure_fraction": 1.5}, {"sma_fast_length": 200}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _v3_manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name, definition in definitions.items():
        if "stop" in name or "loss" in name:
            assert definition["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour harness: real strategy state, stubbed engine surfaces --------------


def _harness(signals, *, long=False, short=False, avg=100.0, positions=None, pending=False,
             **overrides):
    real = V3_CLASS(_v3_config(**overrides))
    held = long or short
    state = {
        "long": long, "short": short, "pending": pending,
        "positions": ([SimpleNamespace(avg_px_open=avg, quantity=Quantity.from_str("2.00"))]
                      if held else []) if positions is None else positions,
    }
    calls = []
    stub = SimpleNamespace(**vars(real))
    stub.config = real.config
    stub.id = "S-1"
    stub.instrument = SimpleNamespace(multiplier=1.0,
                                      make_qty=lambda raw, round_down=True: Quantity.from_str(f"{raw:.2f}"))
    stub.log = SimpleNamespace(error=lambda *a, **k: None, warning=lambda *a, **k: None,
                               info=lambda *a, **k: None)
    stub.portfolio = SimpleNamespace(is_net_long=lambda i: state["long"],
                                     is_net_short=lambda i: state["short"])
    stub.cache = SimpleNamespace(
        positions_open=lambda **kw: state["positions"],
        orders_open=lambda **kw: [object()] if state["pending"] else [],
        orders_inflight=lambda **kw: [],
    )
    stub.cancel_all_orders = lambda i: calls.append(("cancel",))
    stub.close_all_positions = lambda i, reduce_only=False: calls.append(("close", reduce_only))
    stub.order_factory = SimpleNamespace(market=lambda **kw: kw)
    stub.submit_order = lambda order: calls.append(("submit", order))
    for name, fn in vars(V3_CLASS).items():
        if name.startswith("__") or not callable(fn) or isinstance(fn, (staticmethod, classmethod, type)):
            continue
        setattr(stub, name, MethodType(fn, stub))
    stub._advance = lambda *a, **k: signals
    stub._enter = lambda *a, **k: calls.append(("enter",) + a)
    return stub, calls, state


def _mbar(high, low, close, open_=None):
    def val(x):
        return SimpleNamespace(as_double=lambda: x)
    return SimpleNamespace(
        bar_type=_v3_config().bar_type, open=val(close if open_ is None else open_),
        high=val(high), low=val(low), close=val(close), volume=Quantity.from_str("1000"),
    )


def _flat(state):
    state["long"] = state["short"] = False
    state["positions"] = []


def _enters(calls):
    return [c for c in calls if c[0] == "enter"]

NONE = None
LONG = (True, False)
SHORT = (False, True)


def _atr_harness(signals, atr=2.0, **kwargs):
    stub, calls, state = _harness(signals, **kwargs)
    stub._atr = SimpleNamespace(value=atr)
    return stub, calls, state


def test_entries_when_flat_and_none_while_pending_or_without_atr():
    stub, calls, _ = _atr_harness(LONG)
    V3_CLASS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert _enters(calls) == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _atr_harness(SHORT)
    V3_CLASS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert _enters(calls) == [("enter", OrderSide.SELL, 100.0)]
    stub, calls, _ = _atr_harness(LONG, pending=True)
    V3_CLASS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert not _enters(calls)
    stub, calls, _ = _atr_harness(LONG, atr=None)
    V3_CLASS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert not _enters(calls)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _atr_harness(LONG, short=True)
    stub._arm_short(100.0, 2.0)
    V3_CLASS.on_bar(stub, _mbar(100.0, 100.0, 100.0))
    assert calls == [("close", True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0, 2.0)
    _flat(state)
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    assert _enters(calls) == [("enter", OrderSide.BUY, 100.0)]
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, state = _atr_harness(SHORT, long=True)
    stub._arm_long(100.0, 2.0)
    V3_CLASS.on_bar(stub, _mbar(100.0, 100.0, 100.0))
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    assert not _enters(calls)
    _flat(state)
    state["pending"] = True
    stub._deferred_entry = (OrderSide.SELL, 100.0, 2.0)
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    assert not _enters(calls)


def test_atr_stop_latches_reduce_only_without_flip_until_flat():
    # entry 100, ATR 2: stop 96, trail offset 3 -> trail stop 97 from the 100 peak.
    stub, calls, _ = _atr_harness(SHORT, long=True)
    stub._arm_long(100.0, 2.0)
    V3_CLASS.on_bar(stub, _mbar(100.0, 97.01, 97.5))
    assert ("cancel",) not in calls
    stub, calls, state = _atr_harness(SHORT, long=True)
    stub._arm_long(100.0, 2.0)
    V3_CLASS.on_bar(stub, _mbar(100.0, 97.0, 97.5))
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    _flat(state)
    state["pending"] = True
    V3_CLASS.on_bar(stub, _mbar(100.0, 100.0, 100.0))
    assert stub._exit_pending is True and not _enters(calls)
    state["pending"] = False
    V3_CLASS.on_bar(stub, _mbar(100.0, 100.0, 100.0))
    assert stub._exit_pending is False and _enters(calls) == [("enter", OrderSide.SELL, 100.0)]


def test_short_take_profit_and_stop_close_reduce_only():
    stub, calls, _ = _atr_harness(NONE, short=True)
    stub._arm_short(100.0, 2.0)
    V3_CLASS.on_bar(stub, _mbar(100.0, 92.0, 93.0))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _atr_harness(NONE, short=True)
    stub._arm_short(100.0, 2.0)
    V3_CLASS.on_bar(stub, _mbar(103.0, 100.0, 102.0))
    assert calls == [("cancel",), ("close", True)]


def test_partial_take_is_reduce_only_half_close():
    stub, calls, _ = _atr_harness(NONE, long=True)
    stub._arm_long(100.0, 2.0)
    V3_CLASS.on_bar(stub, _mbar(105.0, 104.0, 104.5))
    submits = [c[1] for c in calls if c[0] == "submit"]
    assert len(submits) == 1
    assert submits[0]["reduce_only"] is True and submits[0]["order_side"] == OrderSide.SELL
    assert float(submits[0]["quantity"]) == pytest.approx(1.0)
    assert stub._partial_done is True


def test_restart_with_open_position_rebuilds_atr_levels_from_average_entry():
    stub, calls, _ = _atr_harness(NONE, long=True, avg=200.0)
    V3_CLASS.on_bar(stub, _mbar(200.5, 199.0, 200.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(196.0)
    assert stub._take_profit_price == pytest.approx(208.0)
    assert stub._partial_done is True
    V3_CLASS.on_bar(stub, _mbar(200.5, 197.5, 198.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_without_atr_or_strategy_record_closes():
    stub, calls, _ = _atr_harness(NONE, long=True, atr=None)
    V3_CLASS.on_bar(stub, _mbar(100.0, 100.0, 100.0))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _atr_harness(LONG, short=True, positions=[])
    V3_CLASS.on_bar(stub, _mbar(100.0, 100.0, 100.0))
    assert calls == [("cancel",), ("close", True)] and not _enters(calls)
