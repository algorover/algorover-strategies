import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.triple_ema_crossover import TripleEmaCrossover, TripleEmaCrossoverConfig
from strategies.triple_ema_crossover.strategy import _cross_signal


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class TripleEmaCrossoverTests(unittest.TestCase):
    def test_source_defaults_and_signal_direction(self) -> None:
        config = TripleEmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(int(config.short_ema_length), 9)
        self.assertEqual(int(config.medium_ema_length), 21)
        self.assertEqual(int(config.long_ema_length), 55)
        self.assertEqual(int(config.atr_period), 14)
        self.assertEqual(float(config.atr_multiplier), 1.5)
        self.assertEqual(float(config.risk_reward_ratio), 1.2)
        self.assertEqual(_cross_signal(99.0, 100.0, 102.0, 101.0, 98.0), (True, False))
        self.assertEqual(_cross_signal(101.0, 100.0, 98.0, 99.0, 102.0), (False, True))

    def test_stop_and_target_are_symmetric(self) -> None:
        config = TripleEmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = TripleEmaCrossover(config)
        strategy._arm_exit(100.0, 2.0, is_long=True)
        self.assertAlmostEqual(strategy._stop_price, 97.0)
        self.assertAlmostEqual(strategy._target_price, 103.6)
        strategy._arm_exit(100.0, 2.0, is_long=False)
        self.assertAlmostEqual(strategy._stop_price, 103.0)
        self.assertAlmostEqual(strategy._target_price, 96.4)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = TripleEmaCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            short_ema_length=strategy_values["short_ema_length"],
            medium_ema_length=strategy_values["medium_ema_length"],
            long_ema_length=strategy_values["long_ema_length"],
            atr_period=strategy_values["atr_period"],
            atr_multiplier=strategy_values["atr_multiplier"],
            risk_reward_ratio=strategy_values["risk_reward_ratio"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertLess(config.short_ema_length, config.medium_ema_length)
        self.assertLess(config.medium_ema_length, config.long_ema_length)
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("triple_ema_crossover")
        self.assertIs(descriptor.strategy_cls, TripleEmaCrossover)
        self.assertIs(descriptor.config_cls, TripleEmaCrossoverConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.triple_ema_crossover import strategy as _module
from strategies.triple_ema_crossover.strategy import TripleEmaCrossover as _Strategy
from strategies.triple_ema_crossover.strategy import TripleEmaCrossoverConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._order_quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "triple-ema-crossover"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'short_ema_length': 30},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- stop, target, restart and latch behaviour -------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=10**18)


def _stub(*, long=False, short=False, pending=False, stop=None, target=None, signal=None):
    calls = []
    live = {"long": long, "short": short, "pending": pending}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR, atr_multiplier=1.5, risk_reward_ratio=1.2),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        _exit_pending=False, _stop_price=stop, _target_price=target, signal=signal,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _order_quantity=lambda price: 1.0,
        submit_order=lambda order: calls.append(("enter", order)),
        order_factory=_NS(market=lambda instrument_id, order_side, quantity: order_side),
    )
    stub._update_indicators = lambda bar: stub.signal
    for name in ("_stop_hit", "_target_hit", "_latch_exit", "_enter", "_arm_exit", "_clear_exit"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_signal_enters_and_arms_source_stop():
    stub, calls, _ = _stub(signal=(True, False, 2.0))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY)]
    assert stub._stop_price == 97.0 and stub._target_price == pytest.approx(103.6)


def test_short_signal_enters_short():
    stub, calls, _ = _stub(signal=(False, True, 2.0))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.SELL)] and stub._stop_price == 103.0


def test_source_stop_latches_reduce_only_close_until_flat():
    stub, calls, live = _stub(long=True, stop=97.0, target=110.0)
    _Strategy.on_bar(stub, _mbar(low=97.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=97.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub.signal = (True, False, 2.0)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and _entries(calls) == [("enter", _Side.BUY)]


def test_short_stop_boundary():
    stub, calls, _ = _stub(short=True, stop=103.0, target=90.0)
    _Strategy.on_bar(stub, _mbar(high=102.99))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=103.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_recorded_stop_is_closed():
    stub, calls, _ = _stub(short=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_target_closes_reduce_only():
    stub, calls, _ = _stub(long=True, stop=90.0, target=101.0, signal=(False, True, 2.0))
    _Strategy.on_bar(stub, _mbar(high=101.0))
    assert calls == [("close", True)] and stub._stop_price is None


def test_open_position_blocks_new_entry():
    stub, calls, _ = _stub(long=True, stop=90.0, target=120.0, signal=(False, True, 2.0))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=(True, False, 2.0))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_rejected_sizing_does_not_arm_stop():
    stub, calls, _ = _stub(signal=(True, False, 2.0))
    stub._order_quantity = lambda price: None
    _Strategy.on_bar(stub, _mbar())
    assert calls == [] and stub._stop_price is None


if __name__ == "__main__":
    unittest.main()
