from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dual_momentum_strategy import DualMomentumStrategy
from strategies.dual_momentum_strategy import DualMomentumStrategyConfig
from strategies.dual_momentum_strategy.strategy import DualMomentumSignal
from strategies.dual_momentum_strategy.strategy import source_stop_price
from strategies.dual_momentum_strategy.strategy import source_target_position


class SourceBehaviorTest(unittest.TestCase):
    def test_explicit_source_defaults(self) -> None:
        config = DualMomentumStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.fast_period, 5)
        self.assertEqual(config.slow_period, 10)
        self.assertFalse(config.long_only)
        self.assertEqual(config.stop_loss_pct, 5.0)
        self.assertFalse(config.use_stop_loss)
        self.assertEqual(config.order_fraction, 0.1)
        self.assertEqual(config.leverage, 10.0)

    def test_momentum_direction_and_warmup(self) -> None:
        rising = DualMomentumSignal(2, 3)
        outputs = [rising.update(value) for value in (10.0, 11.0, 12.0, 13.0)]
        self.assertEqual(rising.required_bars, 4)
        self.assertEqual(outputs[-1], (True, False, False, True))

        falling = DualMomentumSignal(2, 3)
        outputs = [falling.update(value) for value in (13.0, 12.0, 11.0, 10.0)]
        self.assertEqual(outputs[-1], (False, True, True, False))

    def test_mixed_momentum_exits_without_reversing(self) -> None:
        mixed = (False, True, False, True)
        self.assertEqual(source_target_position(1, mixed, False), 0)
        self.assertEqual(source_target_position(-1, mixed, False), 0)

    def test_long_only_blocks_short_but_allows_long(self) -> None:
        short_signal = (False, True, True, False)
        long_signal = (True, False, False, True)
        self.assertEqual(source_target_position(0, short_signal, True), 0)
        self.assertEqual(source_target_position(-1, long_signal, True), 1)

    def test_fixed_stop_prices_match_source(self) -> None:
        self.assertEqual(source_stop_price(100.0, 1, 5.0), 95.0)
        self.assertEqual(source_stop_price(100.0, -1, 5.0), 105.0)


class PackageContractTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = DualMomentumStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            signal_bar_spec=strategy["signal_bar_spec"],
            fast_period=strategy["fast_period"],
            slow_period=strategy["slow_period"],
            long_only=strategy["long_only"],
            stop_loss_pct=strategy["stop_loss_pct"],
            use_stop_loss=strategy["use_stop_loss"],
            warmup_days=strategy["warmup_days"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, DualMomentumSignal(config.fast_period, config.slow_period).required_bars)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.dual_momentum_strategy as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategy_types = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [DualMomentumStrategyConfig])
        self.assertEqual(strategy_types, [DualMomentumStrategy])

    def test_local_discovery(self) -> None:
        resolved = resolve_strategy(
            "dual_momentum_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, DualMomentumStrategy)
        self.assertIs(resolved.config_cls, DualMomentumStrategyConfig)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_momentum_strategy import strategy as strategy_module
from strategies.dual_momentum_strategy.strategy import DualMomentumStrategy, DualMomentumStrategyConfig

PACKAGE = Path(__file__).resolve().parents[1]
CLS = DualMomentumStrategy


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
        result = CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=20.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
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
    return DualMomentumStrategyConfig(**cfg)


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


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
LONG = (True, False, False, True)
SHORT = (False, True, True, False)
MIXED = (False, True, False, True)


def _bar_stub(*, side=None, pending=False, signals=(False, False, False, False), source=0,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if side else []
    holder = {"positions": positions if open_positions is None else open_positions,
              "side": side, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0, long_only=False),
        portfolio=SimpleNamespace(is_flat=lambda i: holder["side"] is None,
                                  is_net_long=lambda i: holder["side"] == "long"),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        signal=SimpleNamespace(update=lambda close: signals),
        source_position=source, stop_order_ids=set(), entry_order_sides={},
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: holder["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_stop_hit", "_latch_exit", "_transition_to", "_is_flat"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, holder


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_stop_from_actual_entry_latches_reduce_only_close_until_flat():
    stub, calls, holder = _bar_stub(side="long", source=1, signals=LONG)
    CLS._process_bar(stub, _market_bar(101.0, 95.01, 97.0), allow_orders=True)
    assert calls == []
    CLS._process_bar(stub, _market_bar(101.0, 95.0, 97.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub.source_position == 0
    holder.update(side=None, positions=[], pending=True)
    CLS._process_bar(stub, _market_bar(101.0, 95.0, 97.0), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    holder["pending"] = False
    CLS._process_bar(stub, _market_bar(101.0, 95.0, 97.0), allow_orders=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", 1, 97.0)
    assert stub.source_position == 1


def test_short_stop_boundary():
    stub, calls, _ = _bar_stub(side="short", source=-1, signals=SHORT)
    CLS._process_bar(stub, _market_bar(104.99, 99.0, 103.0), allow_orders=True)
    assert calls == []
    CLS._process_bar(stub, _market_bar(105.0, 99.0, 103.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_signal_exit_is_reduce_only_and_latched():
    stub, calls, _ = _bar_stub(side="long", source=1, signals=MIXED)
    CLS._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub.source_position == 0


def test_reversal_does_not_open_while_opposite_side_open():
    stub, calls, holder = _bar_stub(side="short", source=-1, signals=LONG)
    CLS._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (1, 100.0) and stub.source_position == 0
    event = SimpleNamespace(instrument_id=INSTRUMENT)
    CLS.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (1, 100.0)
    holder.update(side=None, positions=[])
    CLS.on_position_closed(stub, event)
    assert calls[-1] == ("enter", 1, 100.0) and stub.source_position == 1


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(side="long", source=1, open_positions=[], signals=LONG)
    CLS._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_orders=True)
    assert ("close", INSTRUMENT, True) in calls


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.05},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
