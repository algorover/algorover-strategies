import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.low_scanner_smart_tracking_method import LowScannerSmartTrackingMethod
from strategies.low_scanner_smart_tracking_method import LowScannerSmartTrackingMethodConfig
from strategies.low_scanner_smart_tracking_method.strategy import _PineEma
from strategies.low_scanner_smart_tracking_method.strategy import _crossed_above


class LowScannerSmartTrackingMethodTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = LowScannerSmartTrackingMethodConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            scanner_minutes=1440,
            scanner_ema_minutes=60,
            hull_period=24,
            hull_shift=1,
            linreg_length=25,
            stop_loss_pct=25.0,
            take_profit_1_pct=0.5,
            take_profit_2_pct=1.0,
            take_profit_3_pct=1.5,
            take_profit_4_pct=2.0,
            exit_1_pct=25.0,
            exit_2_pct=25.0,
            exit_3_pct=25.0,
            order_fraction=1.0,
            warmup_days=180,
        )
        strategy = LowScannerSmartTrackingMethod(config)
        self.assertEqual(strategy._scanner_wma_period, 3360)
        self.assertEqual(strategy._scanner_ema.period, 140)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = LowScannerSmartTrackingMethodConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            },
        )
        LowScannerSmartTrackingMethod(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, 175)

    def test_ema_uses_sma_seed_then_updates(self):
        ema = _PineEma(3)
        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)

    def test_crossover_requires_transition_from_below(self):
        self.assertTrue(_crossed_above(1.0, 2.0, 3.0, 2.0))
        self.assertFalse(_crossed_above(3.0, 2.0, 4.0, 2.0))
        self.assertFalse(_crossed_above(None, 2.0, 3.0, 2.0))


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.low_scanner_smart_tracking_method import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.LowScannerSmartTrackingMethod
CONFIG_CLS = strategy_module.LowScannerSmartTrackingMethodConfig
SIZE_METHOD = "_qty"
SLUG = "low-scanner-smart-tracking-method"
LEGACY_NOTIONAL = 1.0
INVALID = [{"order_fraction": 1.0, "max_total_exposure_fraction": 0.9}, {"stop_loss_pct": 0.05},
           {"stop_loss_pct": 100.0}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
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
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds



# --- Stop latch / staged targets / restart (stubbed engine) --------------------------
INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_rebuild_entry_state", "_latch_exit", "_handle_exit", "_submit_partial_exit",
         "_open_quantity"]


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _stub(*, long=False, pending=False, signal=False, avg_px_open=100.0, quantity=4.0,
          open_positions=None, entry=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open, quantity=quantity)] if long else []
    cfg = _preset()["strategy"]
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR,
        instrument=SimpleNamespace(make_qty=lambda raw, round_down: raw),
        config=SimpleNamespace(**{**cfg, "instrument_id": INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        cache=SimpleNamespace(positions_open=lambda **kw: positions if open_positions is None else open_positions),
        _exit_pending=False, _exit_stage=0,
        _entry_price=entry, _entry_quantity=None if entry is None else quantity,
        _advance=lambda bar: signal, _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("partial", order["order_side"], order["quantity"],
                                                 order["reduce_only"])),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls


def test_stop_from_average_entry_latches_without_entry():
    stub, calls = _stub(long=True, signal=True, entry=100.0)
    Strategy.on_bar(stub, _market_bar(100.1, 75.0 * 1.0000001, 90.0))
    assert calls == []
    stub, calls = _stub(long=True, signal=True, entry=100.0)
    Strategy.on_bar(stub, _market_bar(100.1, 75.0, 90.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_rebuilds_entry_state_from_cached_position():
    stub, calls = _stub(long=True, avg_px_open=200.0, quantity=8.0)
    Strategy.on_bar(stub, _market_bar(201.0, 199.0, 200.0))
    assert (stub._entry_price, stub._entry_quantity, stub._exit_stage) == (200.0, 8.0, 1)
    assert calls == [("partial", OrderSide.SELL, 2.0, True)]
    stub, calls = _stub(long=True, avg_px_open=200.0, quantity=8.0)
    Strategy.on_bar(stub, _market_bar(200.0, 149.0, 150.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls = _stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_partial_exit_is_capped_at_open_quantity_and_final_target_closes_rest():
    stub, calls = _stub(long=True, entry=100.0, quantity=1.0)
    stub._entry_quantity = 4.0
    stub._exit_stage = 1
    Strategy.on_bar(stub, _market_bar(101.6, 100.0, 101.0))
    assert calls == [("partial", OrderSide.SELL, 1.0, True)]
    stub, calls = _stub(long=True, entry=100.0)
    Strategy.on_bar(stub, _market_bar(102.0, 100.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls = _stub(pending=True, signal=True)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_signal_while_long_does_not_add_exposure():
    stub, calls = _stub(long=True, signal=True, entry=100.0)
    Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
