import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_momentum_oscillator_smart_timing import (
    DualMomentumOscillatorSmartTiming,
    DualMomentumOscillatorSmartTimingConfig,
)
from strategies.dual_momentum_oscillator_smart_timing.strategy import DualMomentumSignal


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DualMomentumOscillatorSmartTimingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_length=14,
            stoch_length=14,
            stoch_smooth_k=3,
            stoch_smooth_d=3,
            rsi_buy_threshold=35.0,
            stoch_buy_threshold=20.0,
            rsi_sell_threshold=70.0,
            stoch_sell_threshold=80.0,
        )
        strategy = DualMomentumOscillatorSmartTiming(config)
        self.assertEqual(strategy.config.rsi_length, 14)
        self.assertEqual(strategy.config.stoch_smooth_d, 3)

    def test_signal_direction_and_strict_thresholds(self) -> None:
        oversold = DualMomentumSignal(
            rsi_length=2,
            stoch_length=2,
            stoch_smooth_k=1,
            stoch_smooth_d=1,
            rsi_buy_threshold=35.0,
            stoch_buy_threshold=20.0,
            rsi_sell_threshold=70.0,
            stoch_sell_threshold=80.0,
        )
        oversold.update(12.0, 10.0, 11.0)
        oversold.update(11.0, 9.0, 10.0)
        snapshot = oversold.update(10.0, 8.0, 8.5)
        self.assertTrue(snapshot.buy)
        self.assertFalse(snapshot.sell)

        overbought = DualMomentumSignal(
            rsi_length=2,
            stoch_length=2,
            stoch_smooth_k=1,
            stoch_smooth_d=1,
            rsi_buy_threshold=35.0,
            stoch_buy_threshold=20.0,
            rsi_sell_threshold=70.0,
            stoch_sell_threshold=80.0,
        )
        overbought.update(10.0, 8.0, 9.0)
        overbought.update(11.0, 9.0, 10.0)
        snapshot = overbought.update(12.0, 10.0, 11.8)
        self.assertFalse(snapshot.buy)
        self.assertTrue(snapshot.sell)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DualMomentumOscillatorSmartTimingConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_momentum_oscillator_smart_timing",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, DualMomentumOscillatorSmartTimingConfig)
        self.assertIs(descriptor.strategy_cls, DualMomentumOscillatorSmartTiming)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dual_momentum_oscillator_smart_timing import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
CLS = DualMomentumOscillatorSmartTiming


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
        result = CLS._quantity(stub, 100.0)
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
    return DualMomentumOscillatorSmartTimingConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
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


def _bar_stub(*, long=False, pending=False, buy=False, sell=False, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    holder = {"positions": positions if open_positions is None else open_positions,
              "long": long, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: holder["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        _exit_pending=False,
        _advance=lambda bar: SimpleNamespace(buy=buy, sell=sell),
        _has_pending=lambda: holder["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, holder


def _market_bar(low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_stop_from_actual_entry_latches_reduce_only_close_until_flat():
    stub, calls, holder = _bar_stub(long=True, buy=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(90.01, 95.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    holder.update(long=False, positions=[], pending=True)
    CLS.on_bar(stub, _market_bar(89.0, 95.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    holder["pending"] = False
    CLS.on_bar(stub, _market_bar(89.0, 95.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 95.0)


def test_source_sell_exit_is_reduce_only_and_latched():
    stub, calls, _ = _bar_stub(long=True, sell=True)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_no_entry_while_long_or_pending():
    stub, calls, _ = _bar_stub(long=True, buy=True)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == []
    stub, calls, _ = _bar_stub(pending=True, buy=True)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
