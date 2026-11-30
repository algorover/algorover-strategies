import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.donchian_risk_turtle.strategy import (
    DonchianRiskTurtleConfig,
    channel_levels,
    risk_coefficient,
)


class DonchianRiskTurtleTests(unittest.TestCase):
    def test_source_default_config_is_constructible(self) -> None:
        config = DonchianRiskTurtleConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
            ),
            risk_percent=2.0,
            fast_channel_period=20,
            slow_channel_period=50,
            allow_long=True,
            allow_short=True,
            warmup_days=5,
        )
        self.assertEqual(config.risk_percent, 2.0)
        self.assertEqual(config.fast_channel_period, 20)
        self.assertEqual(config.slow_channel_period, 50)

    def test_channel_levels_use_fast_midpoint_and_slow_extremes(self) -> None:
        highs = [float(value) for value in range(1, 51)]
        lows = [float(value) for value in range(0, 50)]
        self.assertEqual(
            channel_levels(highs, lows, fast_period=20, slow_period=50),
            (50.0, 0.0, 40.0),
        )

    def test_risk_coefficient_matches_fmz_formula_for_both_directions(self) -> None:
        # Source quantity = equity / close * coefficient: 10000 / 100 * 0.2 = 20.
        self.assertAlmostEqual(
            risk_coefficient(entry_price=110.0, stop_price=99.0, risk_percent=2.0),
            0.2,
        )
        self.assertAlmostEqual(
            risk_coefficient(entry_price=90.0, stop_price=99.0, risk_percent=2.0),
            0.2,
        )
        self.assertEqual(risk_coefficient(entry_price=100.0, stop_price=100.0, risk_percent=2.0), 0.0)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        DonchianRiskTurtleConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            risk_percent=strategy["risk_percent"],
            fast_channel_period=strategy["fast_channel_period"],
            slow_channel_period=strategy["slow_channel_period"],
            allow_long=strategy["allow_long"],
            allow_short=strategy["allow_short"],
            warmup_days=strategy["warmup_days"],
        )
        self.assertTrue(strategy["bar_type"].startswith(strategy["instrument_id"] + "-"))
        self.assertLessEqual(strategy["fast_channel_period"], strategy["slow_channel_period"])
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.donchian_risk_turtle import strategy as strategy_module
from strategies.donchian_risk_turtle.strategy import DonchianRiskTurtle, DonchianRiskTurtleConfig

PACKAGE = _V3Path(__file__).resolve().parents[1]
SLUG = "donchian-risk-turtle"


def _preset() -> dict:
    return _v3_json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _v3_json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = DonchianRiskTurtle._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = base["initial_capital"] * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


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
    tree = _v3_ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return DonchianRiskTurtleConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.6}, {"max_size_multiplier": 1.5}, {"max_total_exposure_fraction": 1.5}, {"risk_percent": 120.0}, {"fast_channel_period": 60}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DonchianRiskTurtle(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DonchianRiskTurtle(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()


# --- V3 leg bound and order-path behaviour ------------------------------------------

INSTRUMENT = "ETHUSDT-PERP.BINANCE"
SIGNAL_BAR = _V3BarType.from_str("ETHUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
CLS = DonchianRiskTurtle


def _size_leg(stub, *, multiplier=1.0, prior=(), reserved=0.0, gross=0.0):
    snapshot = SimpleNamespace(current_equity=stub.config.initial_capital,
                               current_gross_exposure=gross,
                               reserved_open_order_exposure=reserved)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = CLS._qty(stub, 100.0, multiplier, tuple(prior))
    reader.assert_called_once()
    return result, reader.call_args


def test_v3_second_same_bar_leg_counts_first_and_third_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = stub.config.initial_capital * stub.config.order_fraction  # 4000 at multiplier 1
    second, call = _size_leg(stub, prior=[("O-1", leg)])
    assert call.kwargs["exclude_order_ids"] == ("O-1",)
    assert float(second) == pytest.approx(leg / 200.0, abs=0.01)
    approved = _event(capsys)
    assert approved["event"] == "order_sizing.approved"
    assert approved["context"]["reserved_open_order_exposure"] == pytest.approx(leg)
    third, _ = _size_leg(stub, prior=[("O-1", leg), ("O-2", leg)])
    assert third is None
    rejected = _event(capsys)
    assert rejected["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_v3_risk_multiplier_scales_budget_and_is_bounded():
    stub = _sizing_stub()
    half, _ = _size_leg(stub, multiplier=0.5)
    full, _ = _size_leg(stub, multiplier=1.0)
    assert float(half) == pytest.approx(float(full) / 2, abs=0.01)
    config = _config()
    assert config.order_fraction * config.max_size_multiplier * 2 <= config.max_total_exposure_fraction


class _Factory:
    def __init__(self):
        self.count = 0

    def stop_market(self, **kwargs):
        self.count += 1
        return SimpleNamespace(client_order_id=f"O-{self.count}", **kwargs)


def _bar_stub(*, net=0.0, pending=False, levels=(110.0, 90.0, 100.0)):
    calls = []
    state = {"pending": pending, "net": net}
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(
            multiplier=1.0, make_price=lambda p: p,
            make_qty=lambda q, round_down=False: SimpleNamespace(as_double=lambda: q, value=q)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=SIGNAL_BAR,
                               fast_channel_period=20, slow_channel_period=50,
                               allow_long=True, allow_short=True, risk_percent=3.0,
                               max_size_multiplier=1.0),
        portfolio=SimpleNamespace(net_position=lambda i: state["net"],
                                  is_flat=lambda i: state["net"] == 0),
        order_factory=_Factory(), _highs=[], _lows=[],
        _exit_pending=False, _armed=None,
        _append_bar=lambda bar: None,
        _has_pending=lambda: state["pending"],
        _qty=lambda price, m, prior: (calls.append(("size", price, round(m, 6), prior)) or 10.0),
        submit_order=lambda order: calls.append(("submit", order.order_side, order.trigger_price,
                                                 order.reduce_only)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_submit_entries", "_submit_stop"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, close=SimpleNamespace(as_double=lambda: close))


def test_v3_flat_bar_sizes_each_leg_with_prior_leg_reserved():
    stub, calls, _ = _bar_stub()
    with patch.object(strategy_module, "channel_levels", return_value=(110.0, 90.0, 100.0)):
        CLS.on_bar(stub, _market_bar(101.0))
    # risk 3% over the stop distance to the midpoint: 3 / 9.0909 and 3 / 11.1111.
    assert calls == [
        ("size", 101.0, 0.33, ()),
        ("submit", OrderSide.BUY, 110.0, False),
        ("size", 101.0, 0.27, (("O-1", 1010.0),)),
        ("submit", OrderSide.SELL, 90.0, False),
    ]
    assert stub._armed is None


def test_v3_stale_legs_are_replaced_only_after_cancel_confirmation():
    stub, calls, state = _bar_stub(pending=True)
    with patch.object(strategy_module, "channel_levels", return_value=(110.0, 90.0, 100.0)):
        CLS.on_bar(stub, _market_bar(101.0))
    assert calls == [("cancel", INSTRUMENT)]
    CLS.on_order_canceled(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls == [("cancel", INSTRUMENT)]  # another leg is still pending cancel
    state["pending"] = False
    CLS.on_order_canceled(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert [c[0] for c in calls] == ["cancel", "size", "submit", "size", "submit"]


def test_v3_open_position_gets_reduce_only_stop_and_no_entries():
    stub, calls, _ = _bar_stub(net=2.5)
    with patch.object(strategy_module, "channel_levels", return_value=(110.0, 90.0, 100.0)):
        CLS.on_bar(stub, _market_bar(105.0))
    assert calls == [("cancel", INSTRUMENT), ("submit", OrderSide.SELL, 100.0, True)]


def test_v3_gap_through_midpoint_cancels_closes_reduce_only_and_latches():
    stub, calls, state = _bar_stub(net=2.5)
    with patch.object(strategy_module, "channel_levels", return_value=(110.0, 90.0, 100.0)):
        CLS.on_bar(stub, _market_bar(99.0))
        assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
        assert stub._exit_pending is True
        state["net"], state["pending"] = 0.0, True
        CLS.on_bar(stub, _market_bar(99.0))
        assert stub._exit_pending is True and not [c for c in calls if c[0] == "size"]
        state["pending"] = False
        CLS.on_bar(stub, _market_bar(99.0))
    assert stub._exit_pending is False and [c[0] for c in calls][-4:] == ["size", "submit", "size", "submit"]


def test_v3_short_gap_uses_close_above_midpoint():
    stub, calls, _ = _bar_stub(net=-1.0)
    with patch.object(strategy_module, "channel_levels", return_value=(110.0, 90.0, 100.0)):
        CLS.on_bar(stub, _market_bar(100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
