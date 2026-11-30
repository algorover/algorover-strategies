from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.double_supertrend_multi_step_take_profit.strategy import (
    DoubleSupertrendMultiStepTakeProfitStrategyConfig,
)
from strategies.double_supertrend_multi_step_take_profit.strategy import PineAtrState
from strategies.double_supertrend_multi_step_take_profit.strategy import PineSupertrendState
from strategies.double_supertrend_multi_step_take_profit.strategy import decide_signal_action


class DoubleSupertrendMultiStepTakeProfitRulesTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = DoubleSupertrendMultiStepTakeProfitStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            atr_period_1=10,
            factor_1=3.0,
            atr_period_2=5,
            factor_2=4.0,
            use_take_profit=True,
            take_profit_percent_1=6.0,
            take_profit_percent_2=12.0,
            take_profit_percent_3=18.0,
            take_profit_percent_4=50.0,
            take_profit_amount_1=12.0,
            take_profit_amount_2=8.0,
            take_profit_amount_3=4.0,
            take_profit_amount_4=0.0,
            number_of_steps=3,
            trade_direction="Both",
        )
        self.assertEqual((config.atr_period_1, config.factor_1), (10, 3.0))
        self.assertEqual((config.atr_period_2, config.factor_2), (5, 4.0))
        self.assertEqual(
            (
                config.take_profit_percent_1,
                config.take_profit_percent_2,
                config.take_profit_percent_3,
                config.take_profit_percent_4,
            ),
            (6.0, 12.0, 18.0, 50.0),
        )
        self.assertEqual(
            (
                config.take_profit_amount_1,
                config.take_profit_amount_2,
                config.take_profit_amount_3,
                config.take_profit_amount_4,
            ),
            (12.0, 8.0, 4.0, 0.0),
        )
        self.assertEqual((config.number_of_steps, config.trade_direction), (3, "Both"))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        preset = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy = preset["strategy"]
        config = DoubleSupertrendMultiStepTakeProfitStrategyConfig(**strategy)
        self.assertEqual(str(config.instrument_id), preset["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), preset["backtest"]["markets"][0]["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 6, max(config.atr_period_1, config.atr_period_2))

    def test_atr_uses_wilder_seed_and_smoothing(self) -> None:
        indicator = PineAtrState(period=3)
        self.assertIsNone(indicator.update(11.0, 9.0, 10.0))
        self.assertIsNone(indicator.update(13.0, 10.0, 12.0))
        self.assertEqual(indicator.update(14.0, 11.0, 13.0), 8.0 / 3.0)
        self.assertAlmostEqual(indicator.update(18.0, 13.0, 17.0), 31.0 / 9.0)

    def test_supertrend_uses_negative_direction_for_bullish_state(self) -> None:
        indicator = PineSupertrendState(period=1, factor=1.0)
        self.assertEqual(indicator.update(11.0, 9.0, 10.0), 1)
        self.assertEqual(indicator.update(14.0, 12.0, 13.0), -1)
        self.assertEqual(indicator.update(9.0, 7.0, 8.0), 1)

    def test_signal_actions_preserve_entries_exits_and_reversals(self) -> None:
        self.assertEqual(decide_signal_action(-1, -1, "Both", "flat"), "buy")
        self.assertEqual(decide_signal_action(1, 1, "Both", "flat"), "sell")
        self.assertEqual(decide_signal_action(1, 1, "Long", "long"), "close")
        self.assertEqual(decide_signal_action(-1, -1, "Short", "short"), "close")
        self.assertEqual(decide_signal_action(1, 1, "Both", "long"), "sell")
        self.assertEqual(decide_signal_action(-1, -1, "Both", "short"), "buy")
        self.assertEqual(decide_signal_action(-1, 1, "Both", "flat"), "hold")

    def test_invalid_pure_indicator_inputs_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "ATR period"):
            PineAtrState(period=0)
        with self.assertRaisesRegex(ValueError, "Supertrend factor"):
            PineSupertrendState(period=10, factor=0.0)
        with self.assertRaisesRegex(ValueError, "Trade direction"):
            decide_signal_action(-1, -1, "Invalid", "flat")  # type: ignore[arg-type]



# --- Strategy Refactor V3 contract (shared G07 block) ------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.double_supertrend_multi_step_take_profit import strategy as _strategy_module  # noqa: E402

_PKG = _Path(__file__).resolve().parents[1]
_STRATEGY = _strategy_module.DoubleSupertrendMultiStepTakeProfitStrategy
_CONFIG = _strategy_module.DoubleSupertrendMultiStepTakeProfitStrategyConfig
_SIZING = "_quantity"
_SLUG = "double-supertrend-multi-step-take-profit"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.1}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"trade_direction": "Up"}, {"number_of_steps": 5}])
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
    assert c.initial_capital * c.leverage * c.order_fraction == pytest.approx(63924.6, rel=0.01)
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

from strategies.double_supertrend_multi_step_take_profit.strategy import decide_signal_action as _decide  # noqa: E402

_IID = "BTCUSDT-PERP.BINANCE"
_BAR = _BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


def _bar_stub(*, side="flat", inflight=False, open_orders=(), directions=(1, 1), avg_px_open=100.0,
              quantity=2.0, open_positions=None):
    calls = []
    long = side == "long"
    positions = [_NS(avg_px_open=avg_px_open, quantity=quantity, is_long=long)] if side != "flat" else []
    state = {"positions": positions if open_positions is None else open_positions,
             "orders": list(open_orders), "inflight": inflight}
    cfg = {**_preset()["strategy"], "instrument_id": _IID}
    stub = _NS(
        id="S-1", signal_bar_type=_BAR,
        instrument=_NS(make_qty=lambda raw, round_down: _NS(value=int(raw * 1000) / 1000,
                                                            as_double=lambda: int(raw * 1000) / 1000),
                       make_price=lambda px: round(px, 2)),
        config=_NS(**cfg),
        portfolio=_NS(is_net_long=lambda i: side == "long", is_net_short=lambda i: side == "short"),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: state["orders"],
                  orders_inflight=lambda **kw: [object()] if state["inflight"] else []),
        supertrend_1=_NS(update=lambda h, l, c: directions[0]),
        supertrend_2=_NS(update=lambda h, l, c: directions[1]),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda order_side, price: calls.append(("enter", order_side, price)),
        order_factory=_NS(limit=lambda **kw: kw),
        submit_order=lambda order: calls.append(("limit", order["order_side"], order["quantity"].value,
                                                 order["price"], order["reduce_only"])),
    )
    for name in ("_process_bar", "_position_side", "_latch_exit", "_stop_hit", "_is_flat",
                 "_has_pending", "_has_pending_opening_orders", "_has_inflight_orders"):
        setattr(stub, name, _MethodType(getattr(_STRATEGY, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close), ts_event=10**18)


def test_v3_flat_agreement_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(directions=(-1, -1))
    stub._process_bar(_market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("enter", _OrderSide.BUY, 100.0)]
    stub, calls, _ = _bar_stub(directions=(1, 1))
    stub._process_bar(_market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("enter", _OrderSide.SELL, 100.0)]


def test_v3_flat_entry_waits_for_pending_opening_order_but_not_cancelling_take_profit():
    stub, calls, _ = _bar_stub(directions=(-1, -1), open_orders=[_NS(is_reduce_only=False)])
    stub._process_bar(_market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == []
    stub, calls, _ = _bar_stub(directions=(-1, -1), open_orders=[_NS(is_reduce_only=True)])
    stub._process_bar(_market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("enter", _OrderSide.BUY, 100.0)]


def test_v3_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(side="short", directions=(-1, -1))
    stub._process_bar(_market_bar(102.0, 98.0, 101.0), allow_orders=True)
    assert calls == [("cancel", _IID), ("close", _IID, True)]
    assert stub._deferred_entry == (_OrderSide.BUY, 101.0)
    state["positions"] = []
    _STRATEGY.on_position_closed(stub, _NS(instrument_id=_IID))
    assert calls[-2:] == [("cancel", _IID), ("enter", _OrderSide.BUY, 101.0)]
    assert stub._deferred_entry is None


def test_v3_deferred_reversal_not_opened_while_exposed_or_opening_pending():
    stub, calls, _ = _bar_stub(side="long", directions=(1, 1))
    stub._process_bar(_market_bar(102.0, 98.0, 101.0), allow_orders=True)
    _STRATEGY.on_position_closed(stub, _NS(instrument_id=_IID))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(side="long", directions=(1, 1))
    stub2._process_bar(_market_bar(102.0, 98.0, 101.0), allow_orders=True)
    state2["positions"] = []
    state2["inflight"] = True
    _STRATEGY.on_position_closed(stub2, _NS(instrument_id=_IID))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_v3_stop_loss_cancels_and_closes_reduce_only_without_reversal():
    stub, calls, _ = _bar_stub(side="long", directions=(1, 1), avg_px_open=100.0)
    stub._process_bar(_market_bar(101.0, 90.0, 91.0), allow_orders=True)
    assert calls == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(side="short", directions=(1, 1), avg_px_open=100.0)
    stub._process_bar(_market_bar(109.99, 99.0, 105.0), allow_orders=True)
    assert calls == []
    stub._process_bar(_market_bar(110.0, 99.0, 105.0), allow_orders=True)
    assert calls == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(directions=(-1, -1), open_orders=[_NS(is_reduce_only=True)])
    stub._exit_pending = True
    stub._process_bar(_market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["orders"] = []
    stub._process_bar(_market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", _OrderSide.BUY, 100.0)


def test_v3_take_profits_are_reduce_only_and_sized_from_actual_position():
    stub, calls, _ = _bar_stub(side="long", quantity=2.0, avg_px_open=100.0)
    _STRATEGY.on_position_opened(stub, _NS(instrument_id=_IID))
    # Preset amounts 12/8/4 percent of the actual 2.0 position at +6/+12/+18 percent.
    assert calls == [("limit", _OrderSide.SELL, 0.24, 106.0, True),
                     ("limit", _OrderSide.SELL, 0.16, 112.0, True),
                     ("limit", _OrderSide.SELL, 0.08, 118.0, True)]
    stub, calls, _ = _bar_stub(side="short", quantity=1.0, avg_px_open=100.0)
    _STRATEGY.on_position_opened(stub, _NS(instrument_id=_IID))
    assert [c[1:] for c in calls] == [(_OrderSide.BUY, 0.12, 94.0, True), (_OrderSide.BUY, 0.08, 88.0, True),
                                      (_OrderSide.BUY, 0.04, 82.0, True)]


def test_v3_no_take_profits_while_exit_latched():
    stub, calls, _ = _bar_stub(side="long")
    stub._exit_pending = True
    _STRATEGY.on_position_opened(stub, _NS(instrument_id=_IID))
    assert calls == []


def test_v3_long_only_direction_closes_instead_of_reversing():
    assert _decide(1, 1, "Long", "long") == "close"
    stub, calls, _ = _bar_stub(side="long", directions=(1, 1))
    stub.config.trade_direction = "Long"
    stub._process_bar(_market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("cancel", _IID), ("close", _IID, True)] and stub._deferred_entry is None


if __name__ == "__main__":
    unittest.main()
