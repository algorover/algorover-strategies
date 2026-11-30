import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.elders_force_index_atr_trail import EldersForceIndexAtrTrail, EldersForceIndexAtrTrailConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int, volume: float = 100.0) -> Bar:
    ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=px,
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EldersForceIndexAtrTrailConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(EldersForceIndexAtrTrail(config).config.efi_fast_length, 13)

    def test_advance_smoke(self):
        strategy = EldersForceIndexAtrTrail(
            EldersForceIndexAtrTrailConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                efi_fast_length=5,
                efi_long_length=8,
                stdev_length=10,
                atr_length=5,
            ),
        )
        price = 50000.0
        for i in range(60):
            price += 10.0 * (1 if i % 3 else -1)
            strategy._advance(_bar(price, i, volume=50.0 + i), trade=False)



# --- Strategy Refactor V3 contract -------------------------------------------------

import json
from pathlib import Path
import ast as _ast
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest

from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.elders_force_index_atr_trail import strategy as _module
from strategies.elders_force_index_atr_trail.strategy import EldersForceIndexAtrTrail as _Strategy
from strategies.elders_force_index_atr_trail.strategy import EldersForceIndexAtrTrailConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "elders-force-index-atr-trail"


def _v3_preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    capital = cfg["initial_capital"] * 1000.0
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"atr_multiplier_sl": 0.05}])
def test_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    assert profile["shorting_supported"] is True and profile["shorting_required"] is True
    assert manifest["taxonomy"]["directionality"] == "long_short"


_BAR = _BarType.from_str(_v3_preset()["strategy"]["bar_type"])
_INSTRUMENT = _v3_preset()["strategy"]["instrument_id"]


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close))


def _stub(*, long=False, short=False, pending=False, **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_BAR,
        config=_NS(instrument_id=_INSTRUMENT, bar_type=_BAR, **_CFG_EXTRA),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: [object()] if (state["long"] or state["short"]) else []),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        _enter=lambda *args: calls.append(("enter",) + args),
    )
    for key, value in attrs.items():
        setattr(stub, key, value)
    for name in ("_latch_exit", "_is_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_exit_latch_closes_reduce_only_until_flat_without_pending():
    stub, calls, state = _stub(long=True)
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["pending"] = True
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    state["pending"] = False
    assert stub._latch_exit(False) is False and stub._exit_pending is False


_CFG_EXTRA = {"atr_multiplier_sl": 1.5, "trailing_tp_multiplier": 0.5}


def _efi_stub(signal=(False, False, 2.0), **kwargs):
    stub, calls, state = _stub(**kwargs)
    stub._advance = lambda bar, trade: signal
    stub._stop_price = 0.0
    stub._take_profit_price = 0.0
    return stub, calls, state


def test_atr_stop_latches_reduce_only_close():
    stub, calls, _ = _efi_stub(long=True)
    stub._stop_price, stub._take_profit_price = 95.0, 200.0
    _Strategy.on_bar(stub, _market_bar(101.0, 94.0, 100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_atr_stop_latches_reduce_only_close():
    stub, calls, _ = _efi_stub(short=True)
    stub._stop_price, stub._take_profit_price = 105.0, 50.0
    _Strategy.on_bar(stub, _market_bar(104.0, 99.0, 100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_latched_exit_blocks_entries_until_flat_without_pending():
    stub, calls, state = _efi_stub(signal=(True, False, 2.0), pending=True)
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False
    assert ("enter", _OrderSide.BUY, 100.0) in calls


def test_no_entry_while_position_open():
    stub, calls, _ = _efi_stub(signal=(False, True, 2.0), long=True)
    stub._stop_price, stub._take_profit_price = 50.0, 500.0
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
