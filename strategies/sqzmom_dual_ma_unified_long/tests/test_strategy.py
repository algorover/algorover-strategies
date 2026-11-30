import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sqzmom_dual_ma_unified_long import SqzmomDualMaUnifiedLong, SqzmomDualMaUnifiedLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = SqzmomDualMaUnifiedLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = SqzmomDualMaUnifiedLong(config)
        self.assertEqual(strategy.config.scalp_fast, 5)

    def test_advance_smoke(self):
        config = SqzmomDualMaUnifiedLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = SqzmomDualMaUnifiedLong(config)
        bar_type = config.bar_type
        for i in range(70):
            px = 100.0 + i * 0.3
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{px:.2f}"),
                high=Price.from_str(f"{px + 1:.2f}"),
                low=Price.from_str(f"{px - 1:.2f}"),
                close=Price.from_str(f"{px + 0.5:.2f}"),
                volume=Quantity.from_str("1000"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            result = strategy._advance(bar, trade=True)
        self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.sqzmom_dual_ma_unified_long import strategy as _module
from strategies.sqzmom_dual_ma_unified_long.strategy import SqzmomDualMaUnifiedLong as _Strategy
from strategies.sqzmom_dual_ma_unified_long.strategy import SqzmomDualMaUnifiedLongConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "sqzmom-dual-ma-unified-long"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.2},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.15)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch, restart and reversal behaviour --------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price, *a, **k: calls.append(("enter", side)),
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_entry_price", "on_position_closed",
                 *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_SIG = {"scalp_buy": False, "scalp_sell": False, "swing_buy": False, "swing_sell": False}


def _leg_stub(signal=None, *, qty_log=None, held=10.0, **kw):
    stub, calls, live = _stub(methods=("_open_leg", "_close_leg", "_clear_legs", "_stop_hit"), **kw)
    stub._scalp_open = False
    stub._swing_open = False
    stub._leg_qty = {}
    stub.instrument = _NS(multiplier=1.0)
    stub.signal = {**_SIG, **(signal or {})}
    stub._advance = lambda bar, trade: stub.signal
    ids = iter(range(1, 100))
    stub.order_factory = _NS(market=lambda **o: _NS(client_order_id=f"O-{next(ids)}", **o))
    stub.submit_order = lambda order: calls.append(("submit", order.order_side, float(order.quantity),
                                                    getattr(order, "reduce_only", False)))
    log = qty_log if qty_log is not None else []

    def qty(price, prior=()):
        log.append(prior)
        return 3.0
    stub._qty = qty
    for p in live["positions"]:
        p.quantity = held
    return stub, calls, live


def test_same_bar_second_leg_counts_first_leg_as_reserved():
    log = []
    stub, calls, _ = _leg_stub({"scalp_buy": True, "swing_buy": True}, qty_log=log)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("submit", _Side.BUY, 3.0, False), ("submit", _Side.BUY, 3.0, False)]
    assert log == [(), (("O-1", 300.0),)]
    assert stub._scalp_open and stub._swing_open and set(stub._leg_qty) == {"scalp", "swing"}


def test_leg_already_open_is_not_added_again():
    stub, calls, _ = _leg_stub({"scalp_buy": True}, long=True)
    stub._scalp_open = True
    stub._leg_qty = {"scalp": 3.0}
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_leg_exit_sells_recorded_leg_quantity_reduce_only():
    stub, calls, _ = _leg_stub({"scalp_sell": True}, long=True, held=5.0)
    stub._scalp_open = stub._swing_open = True
    stub._leg_qty = {"scalp": 2.0, "swing": 3.0}
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("submit", _Side.SELL, 2.0, True)]
    assert not stub._scalp_open and stub._swing_open and stub._leg_qty == {"swing": 3.0}


def test_leg_exit_is_capped_at_held_quantity():
    stub, calls, _ = _leg_stub({"swing_sell": True}, long=True, held=1.5)
    stub._scalp_open = stub._swing_open = True
    stub._leg_qty = {"scalp": 2.0, "swing": 3.0}
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("submit", _Side.SELL, 1.5, True)]


def test_last_leg_exit_closes_whole_position():
    stub, calls, _ = _leg_stub({"swing_sell": True}, long=True)
    stub._swing_open = True
    stub._leg_qty = {"swing": 3.0}
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and not stub._swing_open


def test_stop_from_actual_fill_latches_and_clears_legs():
    stub, calls, live = _leg_stub(long=True, avg=100.0)
    stub._swing_open = True
    stub._leg_qty = {"swing": 3.0}
    _Strategy.on_bar(stub, _mbar(low=90.01))
    assert calls == []
    stub.signal = {**_SIG, "scalp_buy": True}
    _Strategy.on_bar(stub, _mbar(low=90.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert not stub._swing_open and stub._leg_qty == {}
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "submit"]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("submit", _Side.BUY, 3.0, False)


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _leg_stub(long=True, avg=200.0)
    stub._scalp_open = True
    _Strategy.on_bar(stub, _mbar(high=201.0, low=180.01, close=199.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=201.0, low=180.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_leg_state_is_closed():
    stub, calls, _ = _leg_stub({"scalp_buy": True}, long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_unexpected_short_is_closed():
    stub, calls, _ = _leg_stub(short=True)
    stub._scalp_open = True
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)]


def test_flat_account_clears_stale_leg_flags():
    stub, calls, _ = _leg_stub({"scalp_buy": True})
    stub._scalp_open = True
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("submit", _Side.BUY, 3.0, False)] and stub._scalp_open


def test_pending_order_blocks_legs():
    stub, calls, _ = _leg_stub({"scalp_buy": True}, pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_second_leg_fits_and_third_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    one_leg = cfg.initial_capital * cfg.order_fraction
    assert _size(stub, gross=one_leg) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    snapshot = _NS(current_equity=cfg.initial_capital, current_gross_exposure=one_leg,
                   reserved_open_order_exposure=0.0)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        assert _Strategy._qty(stub, 100.0, (("O-1", one_leg),)) is None
    reader.assert_called_once_with(stub.portfolio, stub.cache, [cfg.instrument_id],
                                   fallback_price=100.0, exclude_order_ids=("O-1",))
    event = _event(capsys)
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"


if __name__ == "__main__":
    unittest.main()
