import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.psar_ema_dual_cross_flip import (
    PsarEmaDualCrossFlip,
    PsarEmaDualCrossFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 150:.2f}"),
        low=Price.from_str(f"{close - 150:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = PsarEmaDualCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(PsarEmaDualCrossFlip(config).config.slow_ema_length, 100)

    def test_advance_smoke(self):
        strategy = PsarEmaDualCrossFlip(
            PsarEmaDualCrossFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                slow_ema_length=10,
                fast_ema_length=3,
            ),
        )
        for i in range(30):
            strategy._advance(_bar(50000.0 + i * 20.0, i), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType as _V3MethodType
from types import SimpleNamespace as _V3NS
from unittest.mock import patch as _v3_patch

import pytest as _v3_pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide as _V3Side
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.psar_ema_dual_cross_flip import strategy as _v3_module
from strategies.psar_ema_dual_cross_flip.strategy import PsarEmaDualCrossFlip as _V3Strategy
from strategies.psar_ema_dual_cross_flip.strategy import PsarEmaDualCrossFlipConfig as _V3Config

_V3_PACKAGE = _V3Path(__file__).resolve().parents[1]
_V3_INSTRUMENT = "INSTR-PERP.BINANCE"


def _v3_preset() -> dict:
    return _v3_json.loads((_V3_PACKAGE / "configs/default.json").read_text())


def _v3_manifest() -> dict:
    return _v3_json.loads((_V3_PACKAGE / "marketplace.json").read_text())


def _v3_sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _V3NS(
        config=_V3NS(**cfg), portfolio=object(), cache=object(),
        instrument=_V3NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                         make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _v3_size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _V3NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _v3_patch.object(_v3_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _V3Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _v3_event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _v3_size(_v3_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _v3_event(capsys)
    two = _v3_size(_v3_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _v3_event(capsys)
    cfg = _v3_preset()["strategy"]
    assert float(one) == _v3_pytest.approx(
        cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == _v3_pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "psar-ema-dual-cross-flip"


@_v3_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _v3_sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _v3_size(stub, **kwargs) is None
    event = _v3_event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((_V3_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return _V3Config(**cfg)


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _V3Strategy(_v3_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _v3_manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _v3_pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for field in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[field]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for field, definition in definitions.items():
        if "stop" in field and field.endswith("pct"):
            assert definition["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _v3_market_bar(high, low, close, open_=None, bar_type=None):
    return _V3NS(bar_type=bar_type, high=_V3NS(as_double=lambda: high),
                 low=_V3NS(as_double=lambda: low), close=_V3NS(as_double=lambda: close),
                 open=_V3NS(as_double=lambda: close if open_ is None else open_))

_V3_SIGNAL = _V3BarType.from_str("INSTR-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _v3_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
             signals=(False, False, 100.0)):
    calls = []
    positions = [_V3NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions, "pending": pending}
    cfg = _v3_preset()["strategy"]
    stub = _V3NS(
        id="S-1", signal_bar_type=_V3_SIGNAL, instrument=object(),
        config=_V3NS(**{**cfg, "instrument_id": _V3_INSTRUMENT}),
        portfolio=_V3NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_V3NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, _V3MethodType(getattr(_V3Strategy, name), stub))
    return stub, calls, state


def _v3_bar(high, low, close):
    return _v3_market_bar(high, low, close, bar_type=_V3_SIGNAL)


def test_v3_flat_signal_enters():
    stub, calls, _ = _v3_stub(signals=(True, False, 99.0))
    _V3Strategy.on_bar(stub, _v3_bar(101.0, 99.5, 100.0))
    assert calls == [("enter", _V3Side.BUY, 100.0)]


def test_v3_psar_breach_close_then_entry_deferred_until_flat():
    stub, calls, state = _v3_stub(short=True, signals=(True, False, 100.5))
    _V3Strategy.on_bar(stub, _v3_bar(101.0, 100.6, 100.8))
    assert calls == [("close", _V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (_V3Side.BUY, 100.8)
    state["positions"] = []
    _V3Strategy.on_position_closed(stub, _V3NS(instrument_id=_V3_INSTRUMENT))
    assert calls[-1] == ("enter", _V3Side.BUY, 100.8)


def test_v3_opposite_signal_without_breach_closes_first():
    stub, calls, _ = _v3_stub(short=True, signals=(True, False, 102.0))
    _V3Strategy.on_bar(stub, _v3_bar(101.0, 99.5, 100.8))
    assert calls == [("close", _V3_INSTRUMENT, True)]
    _V3Strategy.on_position_closed(stub, _V3NS(instrument_id=_V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_deferred_entry_not_opened_while_pending():
    stub, calls, state = _v3_stub(long=True, signals=(False, True, 101.0))
    _V3Strategy.on_bar(stub, _v3_bar(100.5, 99.0, 99.5))
    state["positions"] = []
    state["pending"] = True
    _V3Strategy.on_position_closed(stub, _V3NS(instrument_id=_V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_stop_loss_from_avg_px_open_latches_without_entry():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _v3_stub(long=True, signals=(False, True, 80.0))
    _V3Strategy.on_bar(stub, _v3_bar(100.0, 100.0 - pct, 95.0))
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_short_stop_uses_actual_average_entry():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _v3_stub(short=True, signals=(False, False, 150.0))
    _V3Strategy.on_bar(stub, _v3_bar(100.0 + pct - 0.01, 99.0, 100.0))
    assert calls == []
    _V3Strategy.on_bar(stub, _v3_bar(100.0 + pct, 99.0, 100.0))
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]


def test_v3_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _v3_stub(long=True, open_positions=[], signals=(False, False, 50.0))
    _V3Strategy.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _v3_stub(pending=True, signals=(True, False, 99.0))
    stub._exit_pending = True
    _V3Strategy.on_bar(stub, _v3_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _V3Strategy.on_bar(stub, _v3_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _V3Side.BUY, 100.0)


def test_v3_same_side_signal_does_not_add():
    stub, calls, _ = _v3_stub(long=True, signals=(True, False, 99.0))
    _V3Strategy.on_bar(stub, _v3_bar(101.0, 99.5, 100.0))
    assert calls == []


@_v3_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _v3_pytest.raises(ValueError):
        _V3Strategy(_v3_config(**overrides))


if __name__ == "__main__":
    unittest.main()
