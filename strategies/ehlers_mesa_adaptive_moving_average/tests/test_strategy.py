import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ehlers_mesa_adaptive_moving_average import EhlersMesaAdaptiveMovingAverage
from strategies.ehlers_mesa_adaptive_moving_average import EhlersMesaAdaptiveMovingAverageConfig
from strategies.ehlers_mesa_adaptive_moving_average.strategy import MesaAdaptiveState
from strategies.ehlers_mesa_adaptive_moving_average import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")
CLS = EhlersMesaAdaptiveMovingAverage
CONFIG = EhlersMesaAdaptiveMovingAverageConfig
SIZE = "_quantity"
SLUG = "ehlers-mesa-adaptive-moving-average"
LEGACY_NOTIONAL = 0.3


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = EhlersMesaAdaptiveMovingAverageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            fast_limit=0.4,
            slow_limit=0.04,
        )
        strategy = EhlersMesaAdaptiveMovingAverage(config)
        self.assertEqual(float(strategy.config.fast_limit), 0.4)
        self.assertEqual(float(strategy.config.slow_limit), 0.04)

    def test_state_preserves_signal_direction_and_resets(self):
        state = MesaAdaptiveState(fast_limit=0.4, slow_limit=0.04)
        rising = [state.update(100.0 + index) for index in range(80)]
        self.assertGreater(rising[-1][0], rising[-1][1])
        falling = [state.update(180.0 - 2.0 * index) for index in range(80)]
        self.assertLess(falling[-1][0], falling[-1][1])
        state.reset()
        self.assertEqual(state.update(100.0), (40.0, 8.0))

    def test_slow_limit_must_not_exceed_fast_limit(self):
        with self.assertRaisesRegex(ValueError, "slow_limit"):
            MesaAdaptiveState(fast_limit=0.04, slow_limit=0.4)

    def test_recommended_preset_is_loadable_and_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = document["strategy"]
        config = EhlersMesaAdaptiveMovingAverageConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            fast_limit=strategy_values["fast_limit"],
            slow_limit=strategy_values["slow_limit"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            warmup_days=strategy_values["warmup_days"],
            initial_capital=strategy_values["initial_capital"],
            leverage=strategy_values["leverage"],
            order_fraction=strategy_values["order_fraction"],
            max_equivalent_leverage=strategy_values["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLessEqual(config.slow_limit, config.fast_limit)
        self.assertEqual(document["backtest"]["markets"][0]["bar_type"], strategy_values["bar_type"])


# --- Strategy Refactor V3 contract -------------------------------------------------


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(CLS, SIZE)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    three = _size(_sizing_stub(leverage=3.0, max_equivalent_leverage=10.0))
    _event(capsys)
    base = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert one == pytest.approx(base, abs=0.01)
    assert three == pytest.approx(3 * base, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for v in variant["venues"].values():
            assert v["default_leverage"] == strategy.config.leverage
            assert v["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL, rel=1e-3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"]
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=_price(high), low=_price(low), close=_price(close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_reverse_or_enter"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=(False, True))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True))
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signals=(False, True))
    CLS.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_boundary_cancels_and_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False), avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(101.0, 90.1, 95.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, signals=(False, True), avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(109.9, 99.0, 105.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_or_pending_does_not_trade():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, signals=(True, False))
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT), signal_bar_type=BAR,
        _deferred_entry=(OrderSide.BUY, 1.0),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        unsubscribe_bars=lambda b: calls.append(("unsubscribe", b)),
    )
    CLS.on_stop(stub)
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry is None


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"fast_limit": 0.03},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
