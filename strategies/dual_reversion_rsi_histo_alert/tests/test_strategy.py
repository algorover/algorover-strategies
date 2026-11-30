import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_reversion_rsi_histo_alert import DualReversionRsiHistoAlertStrategy
from strategies.dual_reversion_rsi_histo_alert import DualReversionRsiHistoAlertStrategyConfig


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DualReversionRsiHistoAlertStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            stochastic_length=14,
            stochastic_k_smoothing=1,
            stochastic_d_length=3,
            stochastic_level=50.0,
            rsi_period=13,
            rsi_buy_alert_level=-10.0,
            rsi_sell_alert_level=10.0,
            rsi_histo_modify=1.5,
            reverse=False,
        )
        strategy = DualReversionRsiHistoAlertStrategy(config)
        self.assertEqual(strategy.config.stochastic_length, 14)
        self.assertEqual(strategy.config.stochastic_k_smoothing, 1)
        self.assertEqual(strategy.config.stochastic_d_length, 3)
        self.assertEqual(strategy.config.stochastic_level, 50.0)
        self.assertEqual(strategy.config.rsi_period, 13)
        self.assertEqual(strategy.config.rsi_buy_alert_level, -10.0)
        self.assertEqual(strategy.config.rsi_sell_alert_level, 10.0)
        self.assertEqual(strategy.config.rsi_histo_modify, 1.5)
        self.assertFalse(strategy.config.reverse)

    def test_reversal_predicates_and_persistence_match_source(self) -> None:
        signal = DualReversionRsiHistoAlertStrategy.reversal_signal
        self.assertEqual(
            signal(
                close_two_back=99.0,
                close_previous=100.0,
                close=101.0,
                fast=60.0,
                slow=70.0,
                level=50.0,
                previous=-1,
            ),
            1,
        )
        self.assertEqual(
            signal(
                close_two_back=101.0,
                close_previous=100.0,
                close=99.0,
                fast=40.0,
                slow=30.0,
                level=50.0,
                previous=1,
            ),
            -1,
        )
        self.assertEqual(
            signal(
                close_two_back=99.0,
                close_previous=100.0,
                close=101.0,
                fast=50.0,
                slow=60.0,
                level=50.0,
                previous=-1,
            ),
            -1,
        )

    def test_rsi_ordered_branches_preserve_source_threshold_behavior(self) -> None:
        signal = DualReversionRsiHistoAlertStrategy.rsi_signal
        values = {
            "buy_alert_level": -10.0,
            "sell_alert_level": 10.0,
            "histo_modify": 1.5,
            "previous": 0,
        }
        self.assertEqual(signal(rsi=44.0, **values), 1)
        self.assertEqual(signal(rsi=40.0, **values), -1)
        self.assertEqual(signal(rsi=50.0, **values), 1)

    def test_combination_requires_agreement_and_can_reverse(self) -> None:
        signal = DualReversionRsiHistoAlertStrategy.combined_signal
        self.assertEqual(signal(reversal=1, rsi=1, reverse=False), 1)
        self.assertEqual(signal(reversal=-1, rsi=-1, reverse=False), -1)
        self.assertEqual(signal(reversal=1, rsi=-1, reverse=False), 0)
        self.assertEqual(signal(reversal=1, rsi=1, reverse=True), -1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        config = DualReversionRsiHistoAlertStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        required_bars = (
            config.stochastic_length
            + config.stochastic_k_smoothing
            + config.stochastic_d_length
            - 2
        )
        self.assertGreaterEqual(config.warmup_days, required_bars)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "dual_reversion_rsi_histo_alert",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, DualReversionRsiHistoAlertStrategy)
        self.assertIs(resolved.config_cls, DualReversionRsiHistoAlertStrategyConfig)



import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.dual_reversion_rsi_histo_alert import strategy as strategy_module
from strategies.dual_reversion_rsi_histo_alert.strategy import DualReversionRsiHistoAlertStrategy, DualReversionRsiHistoAlertStrategyConfig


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
        result = DualReversionRsiHistoAlertStrategy._quantity(stub, 100.0)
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
    return DualReversionRsiHistoAlertStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualReversionRsiHistoAlertStrategy(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.0)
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


INSTRUMENT = "ETHUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
              open_positions=None):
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
        _exit_pending=False, _deferred_entry=None, _blocked_signal=0,
        _update_source_state=lambda bar: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_defer_flip"):
        setattr(stub, name, MethodType(getattr(DualReversionRsiHistoAlertStrategy, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=1)
    DualReversionRsiHistoAlertStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    state["positions"] = []
    DualReversionRsiHistoAlertStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal=-1)
    DualReversionRsiHistoAlertStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    DualReversionRsiHistoAlertStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(long=True, signal=-1)
    DualReversionRsiHistoAlertStrategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    DualReversionRsiHistoAlertStrategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_stop_latches_and_blocks_same_side_until_stance_changes():
    stub, calls, state = _bar_stub(long=True, signal=1, avg_px_open=100.0)
    DualReversionRsiHistoAlertStrategy.on_bar(stub, _market_bar(100.5, 95.01, 98.0))
    assert calls == []
    DualReversionRsiHistoAlertStrategy.on_bar(stub, _market_bar(100.5, 95.0, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._blocked_signal == 1
    state.update(positions=[], long=False)
    DualReversionRsiHistoAlertStrategy.on_bar(stub, _market_bar(99.0, 98.0, 98.5))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]
    stub._update_source_state = lambda bar: -1
    DualReversionRsiHistoAlertStrategy.on_bar(stub, _market_bar(99.0, 98.0, 98.5))
    assert calls[-1] == ("enter", OrderSide.SELL, 98.5) and stub._blocked_signal == 0


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    DualReversionRsiHistoAlertStrategy.on_bar(stub, _market_bar(104.99, 99.0, 101.0))
    assert calls == []
    DualReversionRsiHistoAlertStrategy.on_bar(stub, _market_bar(105.0, 99.0, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], signal=1)
    DualReversionRsiHistoAlertStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_neutral_state_clears_block_and_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signal=0)
    stub._blocked_signal = 1
    DualReversionRsiHistoAlertStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._blocked_signal == 0


def test_warmup_signal_none_does_not_trade():
    stub, calls, _ = _bar_stub(signal=None)
    DualReversionRsiHistoAlertStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_same_side_stance_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, signal=1)
    DualReversionRsiHistoAlertStrategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualReversionRsiHistoAlertStrategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
