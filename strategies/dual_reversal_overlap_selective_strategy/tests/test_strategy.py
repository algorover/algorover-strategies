import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_reversal_overlap_selective_strategy import (
    DualReversalOverlapSelectiveStrategy,
    DualReversalOverlapSelectiveStrategyConfig,
)
from strategies.dual_reversal_overlap_selective_strategy.strategy import (
    combined_signal,
    dss_state,
    reversal123_state,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualReversalOverlapSelectiveStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            stochastic_period=14,
            stochastic_k_smoothing=1,
            stochastic_d_period=3,
            stochastic_level=50.0,
            dss_period=10,
            dss_ema_length=9,
            dss_trigger_length=5,
            dss_overbought=80.0,
            dss_oversold=20.0,
            trade_reverse=False,
        )
        self.assertEqual(
            DualReversalOverlapSelectiveStrategy(config).config.stochastic_period,
            14,
        )

    def test_source_signal_directions_and_sticky_states(self) -> None:
        self.assertEqual(
            reversal123_state(
                (90.0, 100.0, 105.0),
                fast=60.0,
                slow=70.0,
                level=50.0,
                previous=0,
            ),
            1,
        )
        self.assertEqual(
            dss_state(
                dss=15.0,
                trigger=10.0,
                overbought=80.0,
                oversold=20.0,
                previous=1,
            ),
            -1,
        )
        self.assertEqual(
            dss_state(
                dss=50.0,
                trigger=50.0,
                overbought=80.0,
                oversold=20.0,
                previous=-1,
            ),
            -1,
        )

    def test_overlap_flat_and_reverse_behavior(self) -> None:
        self.assertEqual(combined_signal(1, 1, False), 1)
        self.assertEqual(combined_signal(-1, -1, False), -1)
        self.assertEqual(combined_signal(1, -1, False), 0)
        self.assertEqual(combined_signal(1, 1, True), -1)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"].copy()
        strategy_data["instrument_id"] = InstrumentId.from_str(strategy_data["instrument_id"])
        strategy_data["bar_type"] = BarType.from_str(strategy_data["bar_type"])
        config = DualReversalOverlapSelectiveStrategyConfig(**strategy_data)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_numeric_pipeline_becomes_ready(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = DualReversalOverlapSelectiveStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
        )
        strategy = DualReversalOverlapSelectiveStrategy(config)
        outputs = []
        for index in range(80):
            close = 100.0 + index * 0.4 + (2.0 if index % 4 == 0 else 0.0)
            outputs.append(
                strategy._advance(
                    _bar(bar_type, close + 1.5, close - 1.0, close, index),
                    trade=False,
                ),
            )
        self.assertTrue(any(output is not None for output in outputs))

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "dual_reversal_overlap_selective_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualReversalOverlapSelectiveStrategy)
        self.assertIs(descriptor.config_cls, DualReversalOverlapSelectiveStrategyConfig)



import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.dual_reversal_overlap_selective_strategy import strategy as strategy_module
from strategies.dual_reversal_overlap_selective_strategy.strategy import DualReversalOverlapSelectiveStrategy, DualReversalOverlapSelectiveStrategyConfig


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = DualReversalOverlapSelectiveStrategy._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=5.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualReversalOverlapSelectiveStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualReversalOverlapSelectiveStrategy(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
S = DualReversalOverlapSelectiveStrategy


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: calls.append(("advance", trade)),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_defer_flip", "_rebalance"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls, state


def _market_bar(high, low):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True)
    S._rebalance(stub, 1, 100.5)
    assert calls == [("close", INSTRUMENT, True)]
    state.update(positions=[], short=False)
    S.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True)
    S._rebalance(stub, -1, 100.0)
    S.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(long=True)
    S._rebalance(stub2, -1, 100.0)
    state2.update(positions=[], long=False)
    stub2._has_pending = lambda: True
    S.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_flat_signal_enters_and_neutral_closes_reduce_only():
    stub, calls, _ = _bar_stub()
    S._rebalance(stub, -1, 99.0)
    assert calls == [("enter", OrderSide.SELL, 99.0)]
    stub2, calls2, _ = _bar_stub(long=True)
    S._rebalance(stub2, 0, 99.0)
    S._rebalance(stub2, 1, 99.0)
    assert calls2 == [("close", INSTRUMENT, True)]


def test_stop_latches_without_trading_until_flat():
    stub, calls, state = _bar_stub(long=True, avg_px_open=100.0)
    S.on_bar(stub, _market_bar(100.5, 95.01))
    assert calls == [("advance", True)]
    calls.clear()
    S.on_bar(stub, _market_bar(100.5, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True), ("advance", False)]
    assert stub._exit_pending is True
    calls.clear()
    state.update(positions=[], long=False)
    stub._has_pending = lambda: True
    S.on_bar(stub, _market_bar(99.0, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("advance", False)]
    calls.clear()
    stub._has_pending = lambda: False
    S.on_bar(stub, _market_bar(99.0, 98.0))
    assert stub._exit_pending is False and calls == [("cancel", INSTRUMENT), ("advance", True)]


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    S.on_bar(stub, _market_bar(104.99, 99.0))
    assert calls == [("advance", True)]
    calls.clear()
    S.on_bar(stub, _market_bar(105.0, 99.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    S.on_bar(stub, _market_bar(101.0, 99.0))
    assert ("close", INSTRUMENT, True) in calls


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
