import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.renko_yin_yang_quant import RenkoYinYangQuant
from strategies.renko_yin_yang_quant import RenkoYinYangQuantConfig
from strategies.renko_yin_yang_quant.strategy import RenkoState
from strategies.renko_yin_yang_quant.strategy import transition_signal


class RenkoStateTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = RenkoYinYangQuantConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
            atr_period=10,
            allow_short=False,
            initial_capital=10000.0,
            order_fraction=1.0,
        )
        strategy = RenkoYinYangQuant(config)
        self.assertEqual(strategy.config.atr_period, 10)
        self.assertFalse(strategy.config.allow_short)
        self.assertEqual(strategy.config.initial_capital * strategy.config.order_fraction, 10000.0)

    def test_atr_uses_wilder_smoothing_after_sma_seed(self):
        state = RenkoState(3)
        state.update(10.0, 11.0, 9.0, 10.0)
        state.update(10.0, 13.0, 9.0, 12.0)
        color = state.update(12.0, 15.0, 10.0, 14.0)
        self.assertTrue(state.ready)
        self.assertEqual(color, 0)
        state.update(14.0, 20.0, 12.0, 18.0)
        self.assertAlmostEqual(state.close_renko, 79.0 / 9.0)

    def test_close_and_open_series_move_independently(self):
        state = RenkoState(3)
        state.update(1.0, 2.0, 0.0, 1.0)
        state.update(1.0, 2.0, 0.0, 1.0)
        self.assertEqual(state.update(1.0, 2.0, 0.0, 1.0), 0)
        self.assertEqual(state.update(1.0, 3.5, 1.0, 3.5), 1)
        self.assertLess(state.open_renko, state.close_renko)
        self.assertEqual(state.update(3.0, 3.0, -1.0, -1.0), -1)
        self.assertGreater(state.open_renko, state.close_renko)

    def test_transition_signal_matches_color_change_condition(self):
        self.assertEqual(transition_signal(-1, 1), 1)
        self.assertEqual(transition_signal(1, -1), -1)
        self.assertEqual(transition_signal(1, 1), 0)
        self.assertEqual(transition_signal(-1, 0), 0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        config = RenkoYinYangQuantConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            atr_period=strategy_values["atr_period"],
            allow_short=strategy_values["allow_short"],
            initial_capital=strategy_values["initial_capital"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(strategy_values["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy_values["bar_type"], market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.atr_period)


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
from strategies.renko_yin_yang_quant import strategy as strategy_module  # noqa: E402
from strategies.renko_yin_yang_quant.strategy import RenkoYinYangQuant, RenkoYinYangQuantConfig  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = RenkoYinYangQuant._quantity(stub, 100.0)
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
    return RenkoYinYangQuantConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RenkoYinYangQuant(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RenkoYinYangQuant(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction == pytest.approx(9500.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_package_discovery_resolves_strategy():
    descriptor = resolve_strategy("renko_yin_yang_quant", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is RenkoYinYangQuant
    assert descriptor.config_cls is RenkoYinYangQuantConfig


def _bar_stub(*, long=False, short=False, pending=False, signal=(0, 0),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0, allow_short=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _pending_entry_side=None, _pending_entry_price=0.0, _stopping=False,
        _signal=lambda *a, **kw: signal,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ('_stop_hit', '_latch_exit', '_is_flat', '_set_position'):
        setattr(stub, name, MethodType(getattr(RenkoYinYangQuant, name), stub))
    return stub, calls, state


def _market_bar(high, low, close, ts_event=0):
    value = lambda x: SimpleNamespace(as_double=lambda: x)  # noqa: E731
    return SimpleNamespace(bar_type=BAR, high=value(high), low=value(low), close=value(close),
                           open=value(close), ts_event=ts_event)


CLOSED = SimpleNamespace(instrument_id=INSTRUMENT)


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signal=(1, 1))
    RenkoYinYangQuant.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(long=True, signal=(-1, -1))
    RenkoYinYangQuant.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._pending_entry_side == OrderSide.SELL
    state.update(positions=[], long=False)
    RenkoYinYangQuant.on_position_closed(stub, CLOSED)
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)
    assert stub._pending_entry_side is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal=(-1, -1))
    RenkoYinYangQuant.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    RenkoYinYangQuant.on_position_closed(stub, CLOSED)
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signal=(-1, -1))
    RenkoYinYangQuant.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2.update(positions=[], long=False, pending=True)
    RenkoYinYangQuant.on_position_closed(stub2, CLOSED)
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    low_ok = 100.0 * (100.0 - 10.0) / 100.0 + 0.01
    RenkoYinYangQuant.on_bar(stub, _market_bar(101.0, low_ok, 99.0))
    assert calls == []
    RenkoYinYangQuant.on_bar(stub, _market_bar(101.0, low_ok - 0.01, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_boundary_blocks_same_bar_flip():
    high_hit = 100.0 * (100.0 + 10.0) / 100.0
    stub, calls, _ = _bar_stub(short=True, signal=(1, 1), avg_px_open=100.0)
    RenkoYinYangQuant.on_bar(stub, _market_bar(high_hit, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._pending_entry_side is None
    stub2, calls2, _ = _bar_stub(short=True, avg_px_open=100.0)
    RenkoYinYangQuant.on_bar(stub2, _market_bar(high_hit - 0.01, 99.0, 100.0))
    assert calls2 == []


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    RenkoYinYangQuant.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_with_record_rebuilds_stop_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    RenkoYinYangQuant.on_bar(stub, _market_bar(201.0, 200.0 * (100.0 - 10.0) / 100.0, 185.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signal=(1, 1))
    stub._exit_pending = True
    RenkoYinYangQuant.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    RenkoYinYangQuant.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_default_long_only_red_transition_closes_without_short_entry():
    stub, calls, _ = _bar_stub(long=True, signal=(-1, -1))
    stub.config.allow_short = False
    RenkoYinYangQuant.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._pending_entry_side is None


if __name__ == "__main__":
    unittest.main()
