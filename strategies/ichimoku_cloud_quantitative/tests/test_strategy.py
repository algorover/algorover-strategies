from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.ichimoku_cloud_quantitative import __all__
from strategies.ichimoku_cloud_quantitative.strategy import (
    IchimokuCloudQuantitativeStrategy,
    IchimokuCloudQuantitativeStrategyConfig,
    IndicatorSnapshot,
    decide_action,
    indicator_snapshot,
)


class IchimokuCloudQuantitativeTests(unittest.TestCase):
    def test_rising_market_generates_source_long_entry(self) -> None:
        closes = [100.0 + index * 0.5 for index in range(60)]
        snapshot = indicator_snapshot(
            highs=[value + 1.0 for value in closes],
            lows=[value - 1.0 for value in closes],
            closes=closes,
            hull_period=14,
            conversion_period=9,
            base_period=26,
            span_b_period=52,
            macd_signal_period=9,
            macd_fast_period=12,
            macd_slow_period=26,
        )
        self.assertIsNotNone(snapshot)
        self.assertEqual(
            decide_action(
                snapshot=snapshot,
                bar_open=closes[-1] - 0.25,
                bar_close=closes[-1],
                decision_threshold=0.001,
                position_side=None,
                open_profit_usd=0.0,
                stop_loss_usd=-500.0,
                take_profit_usd=25000.0,
            ),
            "ENTER_LONG",
        )

    def test_falling_market_generates_source_short_entry(self) -> None:
        closes = [130.0 - index * 0.5 for index in range(60)]
        snapshot = indicator_snapshot(
            highs=[value + 1.0 for value in closes],
            lows=[value - 1.0 for value in closes],
            closes=closes,
            hull_period=14,
            conversion_period=9,
            base_period=26,
            span_b_period=52,
            macd_signal_period=9,
            macd_fast_period=12,
            macd_slow_period=26,
        )
        self.assertIsNotNone(snapshot)
        self.assertEqual(
            decide_action(
                snapshot=snapshot,
                bar_open=closes[-1] + 0.25,
                bar_close=closes[-1],
                decision_threshold=0.001,
                position_side=None,
                open_profit_usd=0.0,
                stop_loss_usd=-500.0,
                take_profit_usd=25000.0,
            ),
            "ENTER_SHORT",
        )

    def test_open_position_only_closes_and_does_not_reverse_same_bar(self) -> None:
        snapshot = IndicatorSnapshot(9.0, 10.0, -0.01, 8.0, 9.0, -1.0, 0.0)
        self.assertEqual(
            decide_action(
                snapshot=snapshot,
                bar_open=11.0,
                bar_close=9.0,
                decision_threshold=0.001,
                position_side="LONG",
                open_profit_usd=0.0,
                stop_loss_usd=-500.0,
                take_profit_usd=25000.0,
            ),
            "CLOSE_LONG",
        )

    def test_dollar_stop_and_profit_target_use_strict_source_comparisons(self) -> None:
        snapshot = IndicatorSnapshot(10.0, 10.0, 0.0, 10.0, 10.0, 0.0, 0.0)
        common = dict(
            snapshot=snapshot,
            bar_open=10.0,
            bar_close=10.0,
            decision_threshold=0.001,
            position_side="SHORT",
            stop_loss_usd=-500.0,
            take_profit_usd=25000.0,
        )
        self.assertIsNone(decide_action(open_profit_usd=-500.0, **common))
        self.assertEqual(decide_action(open_profit_usd=-500.01, **common), "CLOSE_SHORT")
        self.assertIsNone(decide_action(open_profit_usd=25000.0, **common))
        self.assertEqual(decide_action(open_profit_usd=25000.01, **common), "CLOSE_SHORT")

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [IchimokuCloudQuantitativeStrategy, IchimokuCloudQuantitativeStrategyConfig]
        self.assertEqual(
            __all__,
            ["IchimokuCloudQuantitativeStrategy", "IchimokuCloudQuantitativeStrategyConfig"],
        )
        self.assertEqual(sum(issubclass(item, StrategyConfig) for item in exported), 1)
        self.assertEqual(sum(issubclass(item, Strategy) for item in exported), 1)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ichimoku_cloud_quantitative import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = IchimokuCloudQuantitativeStrategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, order_fraction=0.4, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, order_fraction=0.4, max_equivalent_leverage=5.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.4 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ichimoku-cloud-quantitative"
    preset = _size(_sizing_stub())
    _event(capsys)
    assert preset == pytest.approx(100000.0 * 1.0 * 0.95 / 200.0, abs=0.01)


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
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


BAR_TYPE = BarType.from_str(f"{INSTRUMENT}-1-DAY-LAST-EXTERNAL")


def _market_bar(open_, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)  # noqa: E731
    return SimpleNamespace(bar_type=BAR_TYPE, open=value(open_), high=value(max(open_, close)),
                           low=value(min(open_, close)), close=value(close))


def _bar_stub(*, long=False, short=False, pending=False, positions=None, action=None):
    calls = []
    held = [SimpleNamespace(avg_px_open=100.0, quantity=10.0)] if (long or short) else []
    state = {"positions": held if positions is None else positions, "pending": pending,
             "long": long, "short": short, "action": action, "profit": []}
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(multiplier=1.0), _bars=[],
        _last_price=None, _entry_price=None, _entry_quantity=0.0, _entry_side=None,
        _exit_pending=False,
        config=SimpleNamespace(
            instrument_id=INSTRUMENT, bar_type=BAR_TYPE, hull_period=14, conversion_period=9,
            base_period=26, span_b_period=52, macd_signal_period=9, macd_fast_period=12,
            macd_slow_period=26, decision_threshold=0.001, stop_loss_usd=500.0,
            take_profit_usd=25000.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _has_active_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side: calls.append(("enter", side)),
    )
    for name in ("_latch_exit", "_position_side", "_entry_reference", "_open_profit_usd"):
        setattr(stub, name, MethodType(getattr(IchimokuCloudQuantitativeStrategy, name), stub))

    def fake_decide(**kwargs):
        state["profit"].append(kwargs["open_profit_usd"])
        assert kwargs["stop_loss_usd"] == -500.0
        return state["action"]

    return stub, calls, state, fake_decide


def _run_bar(stub, fake_decide, open_=100.0, close=100.0):
    with patch.object(strategy_module, "indicator_snapshot", return_value=object()), \
            patch.object(strategy_module, "decide_action", side_effect=fake_decide):
        IchimokuCloudQuantitativeStrategy.on_bar(stub, _market_bar(open_, close))


def test_dollar_stop_closes_reduce_only_and_latches():
    stub, calls, state, decide = _bar_stub(long=True, action="CLOSE_LONG")
    stub._entry_price, stub._entry_quantity = 100.0, 10.0
    _run_bar(stub, decide, close=49.0)
    assert state["profit"] == [pytest.approx(-510.0)]
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    # Still open next bar: keep closing, never re-enter.
    state["action"] = "ENTER_LONG"
    _run_bar(stub, decide)
    assert calls[-1] == ("close", INSTRUMENT, True)
    assert not [c for c in calls if c[0] == "enter"]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state, decide = _bar_stub(pending=True, action="ENTER_LONG")
    stub._exit_pending = True
    _run_bar(stub, decide)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run_bar(stub, decide)
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY)


def test_restart_rebuilds_dollar_stop_from_avg_px_open():
    stub, calls, state, decide = _bar_stub(short=True, action=None)
    # No recorded entry fill after restart: the reference comes from the cache position.
    _run_bar(stub, decide, close=150.0)
    assert state["profit"] == [pytest.approx(-500.0)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, state, decide = _bar_stub(long=True, positions=[], action="ENTER_LONG")
    _run_bar(stub, decide)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert state["profit"] == []


def test_no_entry_while_position_open_or_orders_pending():
    stub, calls, state, decide = _bar_stub(pending=True, action="ENTER_SHORT")
    _run_bar(stub, decide)
    assert calls == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return IchimokuCloudQuantitativeStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_usd": 0.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        IchimokuCloudQuantitativeStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = IchimokuCloudQuantitativeStrategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy order_notional 100000 on a 100000 balance at leverage 1.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_usd"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    assert manifest["taxonomy"]["directionality"] == "long_short"


if __name__ == "__main__":
    unittest.main()
