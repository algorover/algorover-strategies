import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.rsi_sma_momentum_crossover as strategy_package
from strategies.rsi_sma_momentum_crossover import (
    RsiSmaMomentumCrossover,
    RsiSmaMomentumCrossoverConfig,
)
from strategies.rsi_sma_momentum_crossover.strategy import _cross_signals
from strategies.rsi_sma_momentum_crossover import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"


class RsiSmaMomentumCrossoverTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["RsiSmaMomentumCrossover", "RsiSmaMomentumCrossoverConfig"],
        )
        self.assertTrue(issubclass(RsiSmaMomentumCrossoverConfig, StrategyConfig))
        self.assertTrue(issubclass(RsiSmaMomentumCrossover, Strategy))

    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = RsiSmaMomentumCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_length=3,
            rsi_sma_length=21,
            momentum_sma_length=13,
            threshold=0.0,
            use_ema_filter=False,
            ema_filter_length=200,
            warmup_days=9,
        )
        strategy = RsiSmaMomentumCrossover(config)
        self.assertEqual(strategy.config.rsi_length, 3)
        self.assertFalse(strategy.config.use_ema_filter)

    def test_cross_signals_match_pine_strict_crossing(self) -> None:
        self.assertEqual(_cross_signals(0.0, 0.5, 0.0), (True, False))
        self.assertEqual(_cross_signals(0.5, 0.0, 0.0), (False, False))
        self.assertEqual(_cross_signals(0.5, -0.1, 0.0), (False, True))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = RsiSmaMomentumCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24, config.ema_filter_length)

    def test_marketplace_uses_assigned_version(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "rsi-sma-momentum-crossover")
        major, minor, patch_ = (int(part) for part in payload["version"].split("."))
        self.assertGreaterEqual((major, minor, patch_), (1, 1, 3))


# --- Strategy Refactor V3 contract -------------------------------------------------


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
        result = RsiSmaMomentumCrossover._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    return RsiSmaMomentumCrossoverConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiSmaMomentumCrossover(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False), avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0, threshold=0.0,
                               use_ema_filter=False, bar_type=BAR),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _previous_momentum=-1.0 if signals[0] else (1.0 if signals[1] else 0.5),
        _ema_value=None,
        _advance=lambda close: 1.0 if signals[0] else (-1.0 if signals[1] else 0.5),
        _has_pending_order=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", OrderSide.BUY, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(RsiSmaMomentumCrossover, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_entry_when_flat_and_no_second_entry_while_long():
    stub, calls, _ = _bar_stub(signals=(True, False))
    RsiSmaMomentumCrossover.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    RsiSmaMomentumCrossover.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_crossunder_exit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True))
    RsiSmaMomentumCrossover.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_stop_uses_actual_average_entry_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    RsiSmaMomentumCrossover.on_bar(stub, _market_bar(101.0, 95.01, 96.0))
    assert calls == []
    RsiSmaMomentumCrossover.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_rebuilds_stop_from_cache_position():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    RsiSmaMomentumCrossover.on_bar(stub, _market_bar(201.0, 190.0, 191.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_short_or_unrecorded_position_is_closed():
    stub, calls, _ = _bar_stub(short=True)
    RsiSmaMomentumCrossover.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    RsiSmaMomentumCrossover.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    RsiSmaMomentumCrossover.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_order = lambda: False
    RsiSmaMomentumCrossover.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RsiSmaMomentumCrossover(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
