import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_blackflag_fts_multi_bracket_long import (
    EmaBlackflagFtsMultiBracketLong,
    EmaBlackflagFtsMultiBracketLongConfig,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_advance_warmup(self) -> None:
        strategy = EmaBlackflagFtsMultiBracketLong(
            EmaBlackflagFtsMultiBracketLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        price = 50000.0
        for i in range(1, 40):
            strategy._advance(_bar(price + i * 50, i), trade=False)
        result = strategy._advance(_bar(price + 2000, 40), trade=True)
        self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from decimal import Decimal as _Decimal
from pathlib import Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest

from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ema_blackflag_fts_multi_bracket_long import strategy as _module
from strategies.ema_blackflag_fts_multi_bracket_long.strategy import EmaBlackflagFtsMultiBracketLong as _Strategy
from strategies.ema_blackflag_fts_multi_bracket_long.strategy import (
    EmaBlackflagFtsMultiBracketLongConfig as _Config,
)

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "ema-blackflag-fts-multi-bracket-long"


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


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}])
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


_BAR = _BarType.from_str(_v3_preset()["strategy"]["bar_type"])
_INSTRUMENT = _InstrumentId.from_str(_v3_preset()["strategy"]["instrument_id"])


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close), ts_event=0)


_OVERRIDDEN = {"_open_long", "_has_pending", "_advance", "_qty", "_reduce_fraction"}


def _stub(*, long=False, avg_px_open=100.0, pending=False, signals=(False, False), **state):
    calls = []
    box = {"long": long, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_BAR, config=_v3_config(),
        portfolio=_NS(is_net_long=lambda i: box["long"]),
        cache=_NS(positions_open=lambda **kw: [_NS(avg_px_open=avg_px_open)] if box["long"] else []),
        _atr=_NS(initialized=True, value=5.0),
        _exit_pending=False, _entry_price=0.0, _stop_price=0.0, _tp1=0.0, _tp2=0.0, _tp1_hit=False,
        _has_pending=lambda: box["pending"],
        _advance=lambda bar, trade: signals,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _open_long=lambda price: calls.append(("enter", price)),
        _reduce_fraction=lambda fraction: calls.append(("reduce", fraction)),
    )
    for key, value in state.items():
        setattr(stub, key, value)
    for name, member in vars(_Strategy).items():
        if name.startswith("_") and not name.startswith("__") and callable(member) and name not in _OVERRIDDEN:
            setattr(stub, name, _MethodType(member, stub))
    return stub, calls, box


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_exit_latch_closes_reduce_only_until_flat_without_pending():
    stub, calls, box = _stub(long=True)
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    box["pending"] = True
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    box["pending"] = False
    assert stub._latch_exit(False) is False and stub._exit_pending is False


def test_entry_stop_hit_cancels_closes_and_latches_without_entry():
    stub, calls, _ = _stub(long=True, signals=(True, False), _entry_price=100.0, _stop_price=100.0,
                           _tp1=110.0, _tp2=115.0)
    _Strategy.on_bar(stub, _market_bar(104.0, 99.5, 101.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0 and not _entries(calls)


def test_first_target_reduces_half_and_keeps_position():
    stub, calls, _ = _stub(long=True, _entry_price=100.0, _stop_price=99.0, _tp1=110.0, _tp2=115.0)
    _Strategy.on_bar(stub, _market_bar(111.0, 100.5, 110.0))
    assert calls == [("reduce", 0.5)]
    assert stub._tp1_hit is True and stub._stop_price == 100.0 and stub._exit_pending is False


def _reduce_orders(net):
    # Nautilus ``Portfolio.net_position`` returns a signed Decimal, never a Position (EP-579).
    stub, _, _ = _stub(long=True)
    orders = []
    stub.portfolio.net_position = lambda i: _Decimal(net)
    stub.instrument = _NS(make_qty=lambda q, round_down: _NS(as_double=lambda: q))
    stub.order_factory = _NS(market=lambda **kw: kw)
    stub.submit_order = orders.append
    _Strategy._reduce_fraction(stub, 0.5)
    return orders


def test_reduce_fraction_sells_half_of_decimal_net_long_reduce_only():
    orders = _reduce_orders("2")
    assert len(orders) == 1
    order = orders[0]
    assert order["instrument_id"] == _INSTRUMENT and order["order_side"] == _module.OrderSide.SELL
    assert order["quantity"].as_double() == 1.0 and order["reduce_only"] is True


@_pytest.mark.parametrize("net", ["0", "-2"])
def test_reduce_fraction_skips_flat_or_short_net_position(net):
    assert _reduce_orders(net) == []


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _Strategy.on_bar(stub, _market_bar(205.0, 201.0, 203.0))
    assert calls == []
    assert stub._stop_price == 200.0 and stub._tp1 == 210.0 and stub._tp2 == 215.0
    _Strategy.on_bar(stub, _market_bar(203.0, 199.0, 200.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_no_entry_while_long_or_pending():
    stub, calls, _ = _stub(long=True, signals=(True, False), _entry_price=100.0, _stop_price=90.0,
                           _tp1=110.0, _tp2=115.0)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not _entries(calls)
    stub2, calls2, _ = _stub(pending=True, signals=(True, False))
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert not _entries(calls2)


def test_latched_exit_blocks_entries_until_flat_without_pending():
    stub, calls, box = _stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    box["pending"] = False
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)
    assert stub._stop_price == 100.0 and stub._tp1 == 110.0 and stub._tp2 == 115.0


if __name__ == "__main__":
    unittest.main()
