import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.renko_reversal_tracking import RenkoReversalTracking
from strategies.renko_reversal_tracking import RenkoReversalTrackingConfig
from strategies.renko_reversal_tracking.strategy import reversal_signal


class SignalTests(unittest.TestCase):
    def test_long_signal_matches_source_conditions(self):
        self.assertEqual(reversal_signal(105.0, 103.0, 101.0, 101.0, 104.0), 1)

    def test_short_signal_matches_source_conditions(self):
        self.assertEqual(reversal_signal(100.0, 102.0, 104.0, 104.0, 101.0), -1)

    def test_non_reversal_returns_zero(self):
        self.assertEqual(reversal_signal(105.0, 103.0, 101.0, 104.0, 102.0), 0)

    def test_source_defaults_construct_explicitly(self):
        config = RenkoReversalTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            brick_size_multiplier=1.0,
            use_stop_orders=True,
        )
        strategy = RenkoReversalTracking(config)
        self.assertEqual(strategy.config.brick_size_multiplier, 1.0)
        self.assertTrue(strategy.config.use_stop_orders)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        config = RenkoReversalTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            brick_size_multiplier=strategy_values["brick_size_multiplier"],
            use_stop_orders=strategy_values["use_stop_orders"],
            initial_capital=strategy_values["initial_capital"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(strategy_values["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy_values["bar_type"], market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreater(config.warmup_days, 0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from strategies.renko_reversal_tracking import strategy as strategy_module  # noqa: E402
from strategies.renko_reversal_tracking.strategy import RenkoReversalTracking, RenkoReversalTrackingConfig  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = RenkoReversalTracking._qty(stub, 100.0)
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
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(cfg["initial_capital"] * 2.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return RenkoReversalTrackingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"brick_size_multiplier": -1.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RenkoReversalTracking(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RenkoReversalTracking(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_package_discovery_resolves_strategy():
    descriptor = resolve_strategy("renko_reversal_tracking", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is RenkoReversalTracking
    assert descriptor.config_cls is RenkoReversalTrackingConfig


from collections import deque  # noqa: E402


def _ohlc(open_, high, low, close):
    value = lambda x: SimpleNamespace(as_double=lambda: x)  # noqa: E731
    return SimpleNamespace(bar_type=BAR, open=value(open_), high=value(high), low=value(low),
                           close=value(close))


LONG_SETUP = [_ohlc(105.0, 106.0, 104.0, 104.5), _ohlc(103.0, 103.5, 100.5, 101.0)]
LONG_BAR = _ohlc(101.0, 104.5, 100.8, 104.0)
QUIET_BAR = _ohlc(100.0, 100.5, 99.5, 100.0)


def _stub(*, long=False, short=False, pending=False, open_positions=None, levels=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, brick_size_multiplier=1.5,
                               use_stop_orders=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _bars=deque(LONG_SETUP, maxlen=3), _exit_side=0, _take_profit=None, _stop_loss=None,
        _pending_entry=None, _exit_pending=False, _stopping=False,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price, stop: calls.append(("enter", side, price, stop)),
    )
    if levels is not None:
        stub._exit_side, stub._stop_loss, stub._take_profit = levels
    for name in ("_exit_triggered", "_set_exit_levels", "_clear_exit_levels", "_latch_exit",
                 "_is_flat", "_submit_pending_entry"):
        setattr(stub, name, MethodType(getattr(RenkoReversalTracking, name), stub))
    return stub, calls, state


CLOSED = SimpleNamespace(instrument_id=INSTRUMENT)


def test_flat_signal_places_stop_entry_through_sizing_path():
    stub, calls, _ = _stub()
    RenkoReversalTracking.on_bar(stub, LONG_BAR)
    assert calls == [("cancel", INSTRUMENT), ("enter", OrderSide.BUY, 104.0, 105.0)]
    assert (stub._exit_side, stub._stop_loss, stub._take_profit) == (1, 102.0, 107.0)


def test_replacing_a_live_entry_waits_for_its_cancellation():
    stub, calls, state = _stub(pending=True)
    RenkoReversalTracking.on_bar(stub, LONG_BAR)
    assert calls == [("cancel", INSTRUMENT)]
    RenkoReversalTracking.on_order_canceled(stub, SimpleNamespace())
    assert len(calls) == 1
    state["pending"] = False
    RenkoReversalTracking.on_order_canceled(stub, SimpleNamespace())
    assert calls[-1] == ("enter", OrderSide.BUY, 104.0, 105.0)
    assert stub._pending_entry is None


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True, levels=(-1, 120.0, 80.0))
    RenkoReversalTracking.on_bar(stub, LONG_BAR)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    RenkoReversalTracking.on_position_closed(stub, CLOSED)
    assert not [c for c in calls if c[0] == "enter"]
    state.update(positions=[], short=False)
    RenkoReversalTracking.on_position_closed(stub, CLOSED)
    assert calls[-1] == ("enter", OrderSide.BUY, 104.0, 105.0)


def test_deferred_entry_expires_with_its_bar():
    stub, calls, state = _stub(short=True, levels=(-1, 120.0, 80.0))
    RenkoReversalTracking.on_bar(stub, LONG_BAR)
    state.update(positions=[], short=False)
    RenkoReversalTracking.on_bar(stub, QUIET_BAR)
    RenkoReversalTracking.on_position_closed(stub, CLOSED)
    assert not [c for c in calls if c[0] == "enter"]


def test_brick_stop_triggers_reduce_only_close_and_latch_without_entry():
    stub, calls, _ = _stub(long=True, levels=(1, 101.0, 110.0))
    RenkoReversalTracking.on_bar(stub, _ohlc(101.0, 104.5, 101.01, 104.0))
    assert not [c for c in calls if c[0] == "close"]
    stub2, calls2, _ = _stub(long=True, levels=(1, 101.0, 110.0))
    RenkoReversalTracking.on_bar(stub2, _ohlc(101.0, 104.5, 101.0, 104.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub2._exit_pending is True


def test_restart_position_without_levels_is_closed():
    stub, calls, _ = _stub(long=True)
    RenkoReversalTracking.on_bar(stub, QUIET_BAR)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_position_with_levels_for_the_other_side_is_closed():
    stub, calls, _ = _stub(short=True, levels=(1, 90.0, 120.0))
    RenkoReversalTracking.on_bar(stub, QUIET_BAR)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    RenkoReversalTracking.on_bar(stub, LONG_BAR)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub._bars = deque(LONG_SETUP, maxlen=3)
    RenkoReversalTracking.on_bar(stub, LONG_BAR)
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 104.0, 105.0)


if __name__ == "__main__":
    unittest.main()
