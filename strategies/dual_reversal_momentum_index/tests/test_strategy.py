from __future__ import annotations

import importlib
import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_reversal_momentum_index.strategy import DualReversalMomentumIndex
from strategies.dual_reversal_momentum_index.strategy import DualReversalMomentumIndexConfig
from strategies.dual_reversal_momentum_index.strategy import evaluate_signals


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DualReversalMomentumIndexConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            percent_k_length=5,
            percent_d_length=3,
            smi_limit=50.0,
            allow_long=True,
            allow_short=True,
            warmup_days=3,
        )

        self.assertEqual(config.percent_k_length, 5)
        self.assertEqual(config.percent_d_length, 3)
        self.assertEqual(config.smi_limit, 50.0)
        self.assertIsInstance(DualReversalMomentumIndex(config), Strategy)

    def test_signal_direction_and_body_exit_match_source(self) -> None:
        self.assertEqual(
            evaluate_signals(
                smi_signal=-51.0,
                smi_limit=50.0,
                open_price=101.0,
                close_price=100.0,
                body_average=4.0,
            ),
            (True, False, False, False),
        )
        self.assertEqual(
            evaluate_signals(
                smi_signal=51.0,
                smi_limit=50.0,
                open_price=100.0,
                close_price=103.0,
                body_average=4.0,
            ),
            (False, True, True, False),
        )
        self.assertEqual(
            evaluate_signals(
                smi_signal=0.0,
                smi_limit=50.0,
                open_price=103.0,
                close_price=100.0,
                body_average=4.0,
            ),
            (False, False, False, True),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_payload = payload["strategy"]
        config = DualReversalMomentumIndexConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            **{
                key: value
                for key, value in strategy_payload.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )

        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(
            payload["backtest"]["markets"][0]["instrument_id"],
            strategy_payload["instrument_id"],
        )
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            strategy_payload["bar_type"],
        )

    def test_marketplace_keeps_assigned_slug(self) -> None:
        manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertEqual(manifest["slug"], "dual-reversal-momentum-index")

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        module = importlib.import_module("strategies.dual_reversal_momentum_index")
        concrete_configs = [
            value
            for value in vars(module).values()
            if isinstance(value, type) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(module).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [DualReversalMomentumIndexConfig])
        self.assertEqual(concrete_strategies, [DualReversalMomentumIndex])
        self.assertEqual(
            module.__all__,
            ["DualReversalMomentumIndex", "DualReversalMomentumIndexConfig"],
        )

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_reversal_momentum_index", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualReversalMomentumIndex)
        self.assertIs(descriptor.config_cls, DualReversalMomentumIndexConfig)

# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.dual_reversal_momentum_index import strategy as strategy_module


PACKAGE = PACKAGE_ROOT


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
        result = DualReversalMomentumIndex._quantity(stub, 100.0)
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
    return DualReversalMomentumIndexConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualReversalMomentumIndex(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Legacy capital_pct 100 of account balance -> leverage 1 x order_fraction 1.0.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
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


def _bar_stub(*, long=False, short=False, pending=False, smi=0.0, avg_px_open=100.0,
              open_positions=None, allow_short=True):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "smi": smi}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0, smi_limit=50.0,
                               allow_long=True, allow_short=allow_short),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _blocked_side=0,
        _update=lambda bar: (state["smi"], 4.0),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_defer_flip", "_close_position"):
        setattr(stub, name, MethodType(getattr(DualReversalMomentumIndex, name), stub))
    return stub, calls, state


def _market_bar(open_price, high, low, close):
    value = lambda x: SimpleNamespace(as_double=lambda: x)  # noqa: E731
    return SimpleNamespace(bar_type=SIGNAL_BAR, open=value(open_price), high=value(high),
                           low=value(low), close=value(close))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    # Long position, bullish candle with SMI above the limit -> want_short.
    stub, calls, state = _bar_stub(long=True, smi=60.0)
    DualReversalMomentumIndex.on_bar(stub, _market_bar(100.0, 101.0, 99.5, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    state.update(positions=[], long=False)
    DualReversalMomentumIndex.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.5)


def test_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, smi=60.0)
    DualReversalMomentumIndex.on_bar(stub, _market_bar(100.0, 101.0, 99.5, 100.5))
    DualReversalMomentumIndex.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(long=True, smi=60.0)
    DualReversalMomentumIndex.on_bar(stub2, _market_bar(100.0, 101.0, 99.5, 100.5))
    state2.update(positions=[], long=False)
    stub2._has_pending = lambda: True
    DualReversalMomentumIndex.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_disabled_short_reversal_only_closes():
    stub, calls, _ = _bar_stub(long=True, smi=60.0, allow_short=False)
    DualReversalMomentumIndex.on_bar(stub, _market_bar(100.0, 101.0, 99.5, 100.5))
    assert calls == [("close", INSTRUMENT, True)] and stub._deferred_entry is None


def test_stop_latches_and_blocks_same_side_until_condition_clears():
    stub, calls, state = _bar_stub(long=True, smi=-60.0, avg_px_open=100.0)
    DualReversalMomentumIndex.on_bar(stub, _market_bar(99.0, 99.5, 95.01, 98.0))
    assert calls == []
    DualReversalMomentumIndex.on_bar(stub, _market_bar(99.0, 99.5, 95.0, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._blocked_side == 1
    state.update(positions=[], long=False)
    # Flat now, long condition still true -> no re-entry.
    DualReversalMomentumIndex.on_bar(stub, _market_bar(99.0, 99.5, 97.0, 98.0))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]
    state["smi"] = 0.0
    DualReversalMomentumIndex.on_bar(stub, _market_bar(99.0, 99.5, 97.0, 98.0))
    assert stub._blocked_side == 0
    state["smi"] = -60.0
    DualReversalMomentumIndex.on_bar(stub, _market_bar(99.0, 99.5, 97.0, 98.0))
    assert calls[-1] == ("enter", OrderSide.BUY, 98.0)


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    DualReversalMomentumIndex.on_bar(stub, _market_bar(101.0, 104.99, 100.0, 101.0))
    assert calls == []
    DualReversalMomentumIndex.on_bar(stub, _market_bar(101.0, 105.0, 100.0, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    DualReversalMomentumIndex.on_bar(stub, _market_bar(100.0, 101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, smi=-60.0)
    DualReversalMomentumIndex.on_bar(stub, _market_bar(100.0, 100.5, 99.0, 99.5))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualReversalMomentumIndex(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
