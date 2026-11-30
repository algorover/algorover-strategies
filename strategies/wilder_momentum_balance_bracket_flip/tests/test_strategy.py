import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.wilder_momentum_balance_bracket_flip import (
    WilderMomentumBalanceBracketFlip,
    WilderMomentumBalanceBracketFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 300_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 30:.2f}"),
        low=Price.from_str(f"{close - 30:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = WilderMomentumBalanceBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(config.momentum_period, 2)

    def test_advance_smoke(self):
        strategy = WilderMomentumBalanceBracketFlip(
            WilderMomentumBalanceBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        for i in range(20):
            strategy._advance(_bar(50000.0 + i * 5.0, i), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.wilder_momentum_balance_bracket_flip import strategy as _module
from strategies.wilder_momentum_balance_bracket_flip.strategy import WilderMomentumBalanceBracketFlip as _Strategy
from strategies.wilder_momentum_balance_bracket_flip.strategy import WilderMomentumBalanceBracketFlipConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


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
    assert event["strategy_slug"] == "wilder-momentum-balance-bracket-flip"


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}])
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
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert not {"notional_fraction", "quantity"} & set(preset["strategy"])
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    if "stop_loss_pct" in definitions:
        assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour ----------------------------------------------------------------------

from nautilus_trader.model.enums import OrderType as _Type


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.wilder_momentum_balance_bracket_flip.strategy as strategy_module

    class Recorder:
        def __init__(self, strategy):
            self.strategy = strategy

        def submit_bracket(self, **kwargs):
            order_list = self.strategy.order_factory.bracket(**kwargs)
            self.strategy.submit_order_list(order_list)
            return order_list

        def submit_oco(self, order_list):
            self.strategy.submit_order_list(order_list)

    monkeypatch.setattr(strategy_module, "contingent_orders", Recorder)

_INSTR = "X-PERP.BINANCE"
_REF = (101.0, 99.0, 100.0)


def _mbar():
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(101.0), low=f(99.0), close=f(100.0))


def _order(side, kind=_Type.STOP_MARKET, reduce_only=True):
    return _NS(side=side, order_type=kind, is_reduce_only=reduce_only)


def _stub(*, long=False, short=False, orders=(), signal=(False, False, _REF)):
    calls = []
    live = {"long": long, "short": short, "orders": list(orders), "signal": signal}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(orders_open=lambda **kw: live["orders"], orders_inflight=lambda **kw: []),
        _exit_pending=False,
        _advance=lambda *a, **kw: live["signal"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _submit_bracket=lambda side, ref, price: calls.append(("bracket", side, ref, price)),
    )
    stub._has_pending = lambda: bool(live["orders"])
    for name in ("_has_protective_stop", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_flat_signal_submits_bracket_from_prior_bar():
    stub, calls, _ = _stub(signal=(True, False, _REF))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("bracket", _Side.BUY, _REF, 100.0)]
    stub2, calls2, _ = _stub(signal=(False, True, _REF))
    _Strategy.on_bar(stub2, _mbar())
    assert calls2 == [("bracket", _Side.SELL, _REF, 100.0)]


def test_protected_position_is_left_to_resting_legs():
    stub, calls, _ = _stub(long=True, orders=[_order(_Side.SELL)], signal=(False, True, _REF))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [] and not stub._exit_pending


def test_position_without_resting_stop_is_latched_closed():
    # Restart or rejected stop leg: only a take-profit limit remains.
    stub, calls, live = _stub(short=True, orders=[_order(_Side.BUY, _Type.LIMIT)], signal=(True, False, _REF))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(short=False, orders=[_order(_Side.BUY, _Type.MARKET)])
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "bracket"]
    live["orders"] = []
    live["signal"] = (False, False, _REF)
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not [c for c in calls if c[0] == "bracket"]


def test_wrong_side_or_non_reduce_only_stop_does_not_protect():
    stub, _, _ = _stub(long=True)
    assert not _Strategy._has_protective_stop(stub, is_long=True)
    stub2, _, _ = _stub(long=True, orders=[_order(_Side.BUY), _order(_Side.SELL, reduce_only=False)])
    assert not _Strategy._has_protective_stop(stub2, is_long=True)
    stub3, _, _ = _stub(short=True, orders=[_order(_Side.BUY)])
    assert _Strategy._has_protective_stop(stub3, is_long=False)


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(orders=[_order(_Side.BUY, _Type.MARKET, reduce_only=False)], signal=(True, False, _REF))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_bracket_sizes_entry_and_legs_are_reduce_only():
    from nautilus_trader.common.component import TestClock
    from nautilus_trader.common.factories import OrderFactory
    from nautilus_trader.model.identifiers import InstrumentId, StrategyId, TraderId
    from nautilus_trader.test_kit.providers import TestInstrumentProvider

    instrument = TestInstrumentProvider.btcusdt_perp_binance()
    submitted = []
    stub = _NS(
        instrument=instrument, config=_NS(instrument_id=instrument.id),
        order_factory=OrderFactory(TraderId("TRADER-001"), StrategyId("S-001"), TestClock()),
        _qty=lambda price: instrument.make_qty(0.5),
        submit_order_list=submitted.append,
    )
    _Strategy._submit_bracket(stub, _Side.BUY, (60100.0, 59900.0, 60000.0), 60000.0)
    (order_list,) = submitted
    entry, *legs = order_list.orders
    assert entry.order_type == _Type.MARKET and not entry.is_reduce_only
    assert entry.side == _Side.BUY and float(entry.quantity) == 0.5
    assert {leg.order_type for leg in legs} == {_Type.STOP_MARKET, _Type.LIMIT}
    assert all(leg.is_reduce_only and leg.side == _Side.SELL for leg in legs)


def test_rejected_sizing_submits_nothing():
    from nautilus_trader.test_kit.providers import TestInstrumentProvider

    instrument = TestInstrumentProvider.btcusdt_perp_binance()
    submitted = []
    stub = _NS(instrument=instrument, config=_NS(instrument_id=instrument.id),
               _qty=lambda price: None, submit_order_list=submitted.append)
    _Strategy._submit_bracket(stub, _Side.SELL, (60100.0, 59900.0, 60000.0), 60000.0)
    assert submitted == []


@pytest.mark.parametrize(
    "side, price",
    [
        (_Side.BUY, 60300.0),  # above the prior-bar target 60100: post-only target rejected at once
        (_Side.BUY, 59700.0),  # below the prior-bar stop 59800: stop triggers at once
        (_Side.SELL, 59700.0),  # below the target 59900
        (_Side.SELL, 60300.0),  # above the stop 60200
    ],
)
def test_crossed_prior_bar_exits_skip_the_entry(side, price):
    from nautilus_trader.test_kit.providers import TestInstrumentProvider

    instrument = TestInstrumentProvider.btcusdt_perp_binance()
    submitted, sized = [], []
    stub = _NS(instrument=instrument, config=_NS(instrument_id=instrument.id),
               _qty=lambda p: sized.append(p), submit_order_list=submitted.append)
    _Strategy._submit_bracket(stub, side, (60100.0, 59900.0, 60000.0), price)
    assert submitted == [] and sized == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
