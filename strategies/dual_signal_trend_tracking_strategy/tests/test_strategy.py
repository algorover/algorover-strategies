from __future__ import annotations

import ast
import json
import unittest
from collections import deque
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import dual_signal_trend_tracking_strategy as strategy_package
from strategies.dual_signal_trend_tracking_strategy.strategy import DualSignalTrendTrackingConfig
from strategies.dual_signal_trend_tracking_strategy.strategy import ac_position
from strategies.dual_signal_trend_tracking_strategy.strategy import combined_signal
from strategies.dual_signal_trend_tracking_strategy.strategy import ema_position
from strategies.dual_signal_trend_tracking_strategy.strategy import weighted_average
from strategies.dual_signal_trend_tracking_strategy.strategy import DualSignalTrendTracking
from strategies.dual_signal_trend_tracking_strategy import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Strategy = DualSignalTrendTracking
CONFIG_CLS = DualSignalTrendTrackingConfig
SIZE_METHOD = "_qty"
SLUG = "dual-signal-trend-tracking-strategy"
# Legacy fixed 1 HYPE at the benchmark-window median close 61.133 on 5000 USDT.
LEGACY_NOTIONAL = 0.0122266
STOP_PARAM = "stop_loss_pct"
INVALID = [
    {"order_fraction": 0.02},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"fast_length": 40},
]


class SignalRulesTest(unittest.TestCase):
    def test_ema_state_uses_two_bar_extremes_and_persists_on_equality(self) -> None:
        self.assertEqual(ema_position(100.0, 105.0, 101.0, 104.0, 99.0, 100.0, 0), -1)
        self.assertEqual(ema_position(100.0, 99.0, 95.0, 99.0, 94.0, 100.0, 0), 1)
        self.assertEqual(ema_position(100.0, 100.0, 99.0, 100.0, 99.0, 100.0, -1), -1)

    def test_ac_state_uses_the_source_one_bar_delayed_zero_cross(self) -> None:
        self.assertEqual(ac_position(-0.2, 0.1, 0), 1)
        self.assertEqual(ac_position(0.2, -0.1, 1), -1)
        self.assertEqual(ac_position(-0.2, -0.1, 1), 1)
        self.assertEqual(ac_position(None, 0.1, -1), -1)

    def test_combined_signal_requires_agreement_and_supports_reversal(self) -> None:
        self.assertEqual(combined_signal(1, 1, False), 1)
        self.assertEqual(combined_signal(-1, -1, False), -1)
        self.assertEqual(combined_signal(1, -1, False), 0)
        self.assertEqual(combined_signal(1, 1, True), -1)

    def test_weighted_average_matches_pine_weight_direction(self) -> None:
        values = deque([1.0, 2.0, 3.0], maxlen=3)
        self.assertEqual(weighted_average(values, 3), 14.0 / 6.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DualSignalTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            length=14,
            slow_length=34,
            fast_length=5,
            ma_length=15,
            ema_length=15,
            wma_length=15,
            use_wma=True,
            use_ma=False,
            use_ema=False,
            reverse=False,
            start_day=1,
            start_month=1,
            start_year=2005,
            warmup_days=60,
        )
        self.assertEqual(
            (
                config.length,
                config.slow_length,
                config.fast_length,
                config.ma_length,
                config.ema_length,
                config.wma_length,
            ),
            (14, 34, 5, 15, 15, 15),
        )
        self.assertTrue(config.use_wma)
        self.assertFalse(config.use_ma or config.use_ema or config.reverse)
        self.assertEqual((config.start_year, config.start_month, config.start_day), (2005, 1, 1))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DualSignalTrendTrackingConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        required_bars = config.slow_length + config.fast_length + config.wma_length - 2
        self.assertGreaterEqual(config.warmup_days, required_bars)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_signal_trend_tracking_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "DualSignalTrendTracking")
        self.assertEqual(descriptor.config_cls.__name__, "DualSignalTrendTrackingConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DualSignalTrendTracking", "DualSignalTrendTrackingConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "dual-signal-trend-tracking-strategy")




# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAM (stop parameter name).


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
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _stub(*, position="FLAT", pending=False, state_signal=0, avg_px_open=100.0,
          open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if position != "FLAT" else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "position": position}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0, reverse=False,
                               fast_length=5, slow_length=34, wma_length=15, use_wma=True,
                               use_ma=False, use_ema=False),
        start_time_ns=0,
        price_ema=SimpleNamespace(update_raw=lambda v: None, initialized=False, value=0.0),
        signal_values=deque(maxlen=2), ema_state=state_signal, ac_state=state_signal,
        previous_high=None, previous_low=None, previous_close=None,
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _blocked_direction=0,
        _update_ac=lambda hl2: None,
        _position=lambda: state["position"],
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_apply_signal"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _bar(high, low, close, ts=10):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close), ts_event=ts)


def _run(stub, bar):
    Strategy._process_bar(stub, bar, trade=True)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(position="SHORT", state_signal=1)
    _run(stub, _bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    state["positions"] = []
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_zero_signal_closes_reduce_only():
    stub, calls, _ = _stub(position="LONG", state_signal=0)
    _run(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_stop_latches_and_blocks_same_direction_until_signal_changes():
    stub, calls, state = _stub(position="LONG", state_signal=1, avg_px_open=100.0)
    _run(stub, _bar(101.0, 90.01, 95.0))
    assert calls == []
    _run(stub, _bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._blocked_direction == 1
    state["position"], state["positions"] = "FLAT", []
    _run(stub, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    stub.ema_state = stub.ac_state = 0
    _run(stub, _bar(101.0, 99.0, 100.0))
    assert stub._blocked_direction == 0
    stub.ema_state = stub.ac_state = 1
    _run(stub, _bar(101.0, 99.0, 100.0))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _stub(position="SHORT", state_signal=-1, avg_px_open=100.0)
    _run(stub, _bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(position="LONG", state_signal=1, open_positions=[])
    _run(stub, _bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_pending_orders_block_new_entries():
    stub, calls, _ = _stub(state_signal=1, pending=True)
    _run(stub, _bar(101.0, 99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
