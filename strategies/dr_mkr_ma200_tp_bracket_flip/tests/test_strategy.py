import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dr_mkr_ma200_tp_bracket_flip import DrMkrMa200TpBracketFlip, DrMkrMa200TpBracketFlipConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    px = f"{close:.2f}"
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(px),
        high=Price.from_str(f"{close + 5:.2f}"),
        low=Price.from_str(f"{close - 5:.2f}"),
        close=Price.from_str(px),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = DrMkrMa200TpBracketFlipConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            atr_length=5,
            sma_length=5,
            regression_period=10,
            ma200_length=12,
            gaussian_band=3.0,
            epanechnikov_band=3.0,
        )
        self.strategy = DrMkrMa200TpBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.tp1_pct, 1.5)

    def test_advance_numeric_path(self) -> None:
        close = 100.0
        for index in range(30):
            close += 0.5
            bar = _bar(self.bar_type, close, index)
            result = self.strategy._advance(bar, trade=False)
            if index >= 12:
                self.assertIsNone(result)



# --- Strategy Refactor V3 contract (shared G07 block) ------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.dr_mkr_ma200_tp_bracket_flip import strategy as _strategy_module  # noqa: E402

_PKG = _Path(__file__).resolve().parents[1]
_STRATEGY = _strategy_module.DrMkrMa200TpBracketFlip
_CONFIG = _strategy_module.DrMkrMa200TpBracketFlipConfig
_SIZING = "_qty"
_SLUG = "dr-mkr-ma200-tp-bracket-flip"


def _preset() -> dict:
    return _json.loads((_PKG / "configs/default.json").read_text())


def _manifest() -> dict:
    return _json.loads((_PKG / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_STRATEGY, _SIZING)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=10.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PKG / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"tp1_fraction": 0.5}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _STRATEGY(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _STRATEGY(_config())
    c = strategy.config
    manifest = _manifest()
    profile = manifest["execution_profile"]
    venues = [*preset["backtest"]["venues"].values(),
              *[v for variant in preset["backtest"].get("venue_variants", {}).values()
                for v in variant["venues"].values()]]
    for venue in venues:
        assert c.initial_capital == venue["starting_balance"]
        assert c.leverage == venue["default_leverage"]
    assert c.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage * c.order_fraction
    assert c.initial_capital * c.leverage * c.order_fraction == pytest.approx(30000.0, rel=0.01)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name, definition in definitions.items():
        if "stop" in name and definition["value_type"] == "number":
            bounds = definition.get("constraints", {})
            assert bounds.get("minimum", 0) > 0 or bounds.get("exclusive_minimum", -1) >= 0, name
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds



from types import MethodType as _MethodType  # noqa: E402

from nautilus_trader.model.enums import OrderSide as _OrderSide  # noqa: E402

_IID = "ETHUSDT-PERP.BINANCE"
_BAR = _BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
_NONE = {"buy": False, "sell": False}
_BUY = {"buy": True, "sell": False}
_SELL = {"buy": False, "sell": True}


def _bar_stub(*, long=False, short=False, pending=False, signal=_NONE, quantity=10.0):
    calls = []
    cfg = {**_preset()["strategy"]}
    cfg.update(instrument_id=_IID, tp1_pct=1.5, tp2_pct=3.0, tp3_pct=4.5,
               tp1_fraction=0.33, tp2_fraction=0.33, tp3_fraction=0.34)
    position = _NS(quantity=quantity, is_long=long)
    state = {"positions": [position] if (long or short) else []}
    stub = _NS(
        id="S-1", signal_bar_type=_BAR,
        instrument=_NS(make_qty=lambda raw, round_down: _NS(as_double=lambda: int(raw * 100) / 100,
                                                            value=int(raw * 100) / 100)),
        config=_NS(**cfg),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order["order_side"],
                                                 order["quantity"].value, order.get("reduce_only", False))),
        _exit_pending=False, _deferred_entry=None,
        _entry_price=0.0, _tp_prices=[], _tp_hit=[], _stop_price=0.0, _side=0,
        _advance=lambda bar, trade: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _qty=lambda price: _NS(value=1.0),
    )
    for name in ("_manage_brackets", "_close_fraction", "_latch_exit", "_is_flat", "_clear_brackets",
                 "_arm_brackets_long", "_arm_brackets_short", "_enter"):
        setattr(stub, name, _MethodType(getattr(_STRATEGY, name), stub))
    stub.order_factory = _NS(market=lambda **kw: {**kw, "quantity": _NS(value=float(getattr(kw["quantity"], "value", 0)))})
    return stub, calls, state


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close))


def test_v3_entry_arms_brackets_only_when_submitted():
    stub, calls, _ = _bar_stub(signal=_BUY)
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("submit", _OrderSide.BUY, 1.0, False)]
    assert stub._side == 1 and stub._stop_price == pytest.approx(99.0)
    stub2, calls2, _ = _bar_stub(signal=_SELL)
    stub2._qty = lambda price: None
    _STRATEGY.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == [] and stub2._side == 0


def test_v3_partial_take_profits_are_reduce_only_from_actual_position():
    stub, calls, state = _bar_stub(long=True, quantity=10.0)
    stub._arm_brackets_long(100.0)
    _STRATEGY.on_bar(stub, _market_bar(101.6, 99.5, 101.0))
    assert calls == [("submit", _OrderSide.SELL, 3.3, True)]
    state["positions"][0].quantity = 6.7
    _STRATEGY.on_bar(stub, _market_bar(104.6, 100.0, 104.0))
    assert calls[1:] == [("submit", _OrderSide.SELL, 2.21, True), ("submit", _OrderSide.SELL, 2.27, True)]
    assert stub._tp_hit == [True, True, True]


def test_v3_stop_breach_cancels_and_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(short=True, signal=_BUY)
    stub._arm_brackets_short(100.0)
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.5, 100.5))
    assert calls == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_position_without_armed_brackets_is_closed():
    stub, calls, _ = _bar_stub(long=True)
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls == [("cancel", _IID), ("close", _IID, True)]


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=_BUY)
    stub._arm_brackets_short(100.0)
    _STRATEGY.on_bar(stub, _market_bar(100.5, 99.8, 100.2))
    assert calls == [("close", _IID, True)]
    assert stub._deferred_entry == (_OrderSide.BUY, 100.2)
    state["positions"] = []
    _STRATEGY.on_position_closed(stub, _NS(instrument_id=_IID))
    assert calls[-1] == ("submit", _OrderSide.BUY, 1.0, False)
    assert stub._side == 1 and stub._deferred_entry is None


def test_v3_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal=_SELL)
    stub._arm_brackets_long(100.0)
    _STRATEGY.on_bar(stub, _market_bar(100.5, 99.8, 100.2))
    _STRATEGY.on_position_closed(stub, _NS(instrument_id=_IID))
    assert not [c for c in calls if c[0] == "submit"]
    stub2, calls2, state2 = _bar_stub(long=True, signal=_SELL)
    stub2._arm_brackets_long(100.0)
    _STRATEGY.on_bar(stub2, _market_bar(100.5, 99.8, 100.2))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    _STRATEGY.on_position_closed(stub2, _NS(instrument_id=_IID))
    assert not [c for c in calls2 if c[0] == "submit"]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=_BUY)
    stub._exit_pending = True
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    stub._has_pending = lambda: False
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("submit", _OrderSide.BUY, 1.0, False)


if __name__ == "__main__":
    unittest.main()
