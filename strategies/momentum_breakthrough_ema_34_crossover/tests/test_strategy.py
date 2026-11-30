import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_breakthrough_ema_34_crossover import MomentumBreakthroughEma34Crossover
from strategies.momentum_breakthrough_ema_34_crossover import MomentumBreakthroughEma34CrossoverConfig
from strategies.momentum_breakthrough_ema_34_crossover.strategy import breakout_signal
from strategies.momentum_breakthrough_ema_34_crossover.strategy import close_exit_trigger


class MomentumBreakthroughEma34CrossoverTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = MomentumBreakthroughEma34CrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_period=34,
            exit_points=50.0,
            warmup_days=2,
        )
        strategy = MomentumBreakthroughEma34Crossover(config)
        self.assertEqual(strategy.config.ema_period, 34)
        self.assertEqual(strategy.config.exit_points, 50.0)

    def test_breakout_signal_preserves_source_direction(self):
        self.assertEqual(breakout_signal(99.0, 100.0, 98.0, 102.0, 101.0, 99.0), 1)
        self.assertEqual(breakout_signal(101.0, 102.0, 100.0, 98.0, 101.0, 99.0), -1)
        self.assertEqual(breakout_signal(99.0, 100.0, 98.0, 100.0, 101.0, 99.0), 0)

    def test_exit_uses_close_and_favorable_points_only(self):
        self.assertTrue(close_exit_trigger(1, 150.0, 100.0, 50.0))
        self.assertFalse(close_exit_trigger(1, 49.0, 100.0, 50.0))
        self.assertTrue(close_exit_trigger(-1, 50.0, 100.0, 50.0))
        self.assertFalse(close_exit_trigger(-1, 151.0, 100.0, 50.0))
        self.assertFalse(close_exit_trigger(0, 150.0, 100.0, 50.0))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_config = preset["strategy"]
        config = MomentumBreakthroughEma34CrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy_config["instrument_id"]),
            bar_type=BarType.from_str(strategy_config["bar_type"]),
            ema_period=strategy_config["ema_period"],
            exit_points=strategy_config["exit_points"],
            warmup_days=strategy_config["warmup_days"],
        )
        self.assertGreater(config.ema_period, 0)
        self.assertGreater(config.exit_points, 0.0)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        market = preset["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))

    def test_package_exports_exact_strategy_types(self):
        import strategies.momentum_breakthrough_ema_34_crossover as package

        self.assertEqual(
            package.__all__,
            ["MomentumBreakthroughEma34Crossover", "MomentumBreakthroughEma34CrossoverConfig"],
        )

    def test_marketplace_uses_assigned_version(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        marketplace = json.loads(path.read_text(encoding="utf-8"))
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(marketplace["slug"], "momentum-breakthrough-ema-34-crossover")

    def test_local_discovery_resolves_package(self):
        resolved = resolve_strategy(
            "momentum_breakthrough_ema_34_crossover",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(resolved.strategy_cls.__name__, "MomentumBreakthroughEma34Crossover")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.momentum_breakthrough_ema_34_crossover import strategy as strategy_module  # noqa: E402
from strategies.momentum_breakthrough_ema_34_crossover.strategy import stop_loss_hit  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = MomentumBreakthroughEma34Crossover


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
        result = Cls._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=5.0, max_equivalent_leverage=5.0))
    _event(capsys)
    assert one == pytest.approx(10000.0 * 1.0 * 0.0061133 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(10000.0 * 5.0 * 0.0061133 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "momentum-breakthrough-ema-34-crossover"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    leg = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": leg}
    elif kind == "reservation":
        kwargs = {"reserved": leg}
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


def test_stop_loss_hit_uses_scaled_boundaries():
    assert stop_loss_hit(1, 90.0, 95.0, 100.0, 10.0)
    assert not stop_loss_hit(1, 90.01, 95.0, 100.0, 10.0)
    assert stop_loss_hit(-1, 100.0, 110.0, 100.0, 10.0)
    assert not stop_loss_hit(-1, 100.0, 109.99, 100.0, 10.0)
    assert not stop_loss_hit(0, 1.0, 1000.0, 100.0, 10.0)


def _bar_stub(*, side=0, pending=False, signal=0, avg_px_open=100.0, latest=None, positions=None):
    calls = []
    state = {"side": side, "pending": pending,
             "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if side else [])
             if positions is None else positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), signal_bar_type="BT", instrument=object(),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _latest_signal_price=latest, _exit_pending=False, _deferred_entry=None,
        _advance_indicators=lambda bar: calls.append(("signal",)) or state.get("signal", signal),
        _position_side=lambda: state["side"],
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda s, price: calls.append(("enter", s, price)),
    )
    for name in ("_latch_exit", "_average_entry", "_exit_triggered"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(bar_type="BT",
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _orders(calls):
    return [c for c in calls if c[0] != "signal"]


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signal=-1)
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("enter", OrderSide.SELL, 100.0)]
    assert stub._latest_signal_price == 100.0


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(side=1, signal=-1, latest=100.0)
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    state["side"] = 0
    state["pending"] = True
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    state["pending"] = False
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_stop_touch_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(side=1, avg_px_open=100.0, latest=100.0)
    Cls.on_bar(stub, _bar(100.0, 90.01, 95.0))
    assert _orders(calls) == []
    Cls.on_bar(stub, _bar(100.0, 90.0, 95.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(side=0, positions=[], pending=True, signal=1)
    Cls.on_bar(stub, _bar(96.0, 95.0, 95.5))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Cls.on_bar(stub, _bar(96.0, 95.0, 95.5))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 95.5)


def test_short_favorable_points_exit_latches():
    stub, calls, _ = _bar_stub(side=-1, avg_px_open=100.0, latest=100.0)
    Cls.on_bar(stub, _bar(51.0, 49.0, 50.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert calls.count(("signal",)) == 1


def test_restart_without_signal_reference_rebuilds_stop_from_average_entry():
    stub, calls, _ = _bar_stub(side=-1, avg_px_open=100.0, latest=None)
    Cls.on_bar(stub, _bar(109.0, 100.0, 105.0))
    assert _orders(calls) == []
    Cls.on_bar(stub, _bar(110.0, 100.0, 105.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_without_position_record_is_closed():
    stub, calls, _ = _bar_stub(side=1, positions=[])
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return MomentumBreakthroughEma34CrossoverConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.01},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy 1 HYPE at the 2026-05-22..2026-08-20 median daily close 61.133.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(61.133)
    assert notional >= 5.0  # Binance HYPEUSDT minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
