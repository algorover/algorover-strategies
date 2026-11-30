import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_adaptive_filter import (
    DualMovingAverageAdaptiveFilter,
    DualMovingAverageAdaptiveFilterConfig,
)
from strategies.dual_moving_average_adaptive_filter.strategy import (
    HmaState,
    SmaState,
    WilliamsRState,
    source_signals,
)


class IndicatorAndSignalTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualMovingAverageAdaptiveFilterConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            ma_length=100,
            smoothed_ma_length=200,
            swing_lookback=20,
            hma_length=70,
            ignore_n_candles=1,
            run_up_threshold_pct=0.5,
            williams_length=14,
            warmup_days=8,
        )
        strategy = DualMovingAverageAdaptiveFilter(config)
        self.assertEqual(strategy.config.ma_length, 100)
        self.assertEqual(strategy.config.smoothed_ma_length, 200)
        self.assertEqual(strategy.config.swing_lookback, 20)
        self.assertEqual(strategy.config.hma_length, 70)
        self.assertEqual(strategy.config.ignore_n_candles, 1)
        self.assertEqual(strategy.config.run_up_threshold_pct, 0.5)
        self.assertEqual(strategy.config.williams_length, 14)

    def test_nested_sma_requires_both_source_windows(self):
        first = SmaState(2)
        second = SmaState(3)
        outputs = []
        for value in (1.0, 2.0, 3.0, 4.0):
            inner = first.update(value)
            outputs.append(second.update(inner) if inner is not None else None)
        self.assertEqual(outputs, [None, None, None, 2.5])

    def test_williams_r_uses_high_low_window(self):
        state = WilliamsRState(3)
        self.assertIsNone(state.update(10.0, 5.0, 7.0))
        self.assertIsNone(state.update(12.0, 6.0, 9.0))
        self.assertAlmostEqual(state.update(11.0, 4.0, 10.0), -25.0)

    def test_hma_becomes_available_after_source_and_root_windows(self):
        state = HmaState(4)
        values = [state.update(value) for value in (1.0, 2.0, 3.0, 4.0, 5.0)]
        self.assertEqual(values[:4], [None, None, None, None])
        self.assertIsNotNone(values[4])

    def test_primary_entry_and_each_exit_preserve_source_direction(self):
        common = dict(
            open_price=109.0,
            close=110.0,
            previous_close=108.0,
            previous_high=108.3,
            previous_low=108.0,
            xma=105.0,
            smoothed_xma=100.0,
            percent_r=-10.0,
            previous_percent_r=(-12.0, -14.0, -16.0),
            hma=104.0,
            previous_hma=103.0,
            ema_values=(104.0, 103.0, 102.0, 101.0),
            previous_daily_close=109.0,
            run_up_threshold_pct=0.5,
        )
        self.assertEqual(source_signals(**common), (True, False))
        below_both = {**common, "close": 90.0, "xma": 100.0, "smoothed_xma": 95.0}
        self.assertEqual(source_signals(**below_both), (False, True))
        crossed = {**common, "xma": 99.0, "smoothed_xma": 100.0}
        self.assertEqual(source_signals(**crossed), (True, True))
        oversold = {**common, "percent_r": -85.0}
        self.assertEqual(source_signals(**oversold), (False, True))

    def test_run_up_filter_blocks_otherwise_valid_entry(self):
        entry, exit_long = source_signals(
            open_price=109.0,
            close=110.0,
            previous_close=108.0,
            previous_high=110.0,
            previous_low=100.0,
            xma=105.0,
            smoothed_xma=100.0,
            percent_r=-10.0,
            previous_percent_r=(-12.0, -14.0, -16.0),
            hma=104.0,
            previous_hma=103.0,
            ema_values=(104.0, 103.0, 102.0, 101.0),
            previous_daily_close=109.0,
            run_up_threshold_pct=0.5,
        )
        self.assertFalse(entry)
        self.assertFalse(exit_long)


class PackageContractTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        config = DualMovingAverageAdaptiveFilterConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days, 7)
        self.assertFalse(payload["backtest"]["download"])

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dual_moving_average_adaptive_filter",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMovingAverageAdaptiveFilter)
        self.assertIs(descriptor.config_cls, DualMovingAverageAdaptiveFilterConfig)

    def test_package_exports_exactly_one_strategy_and_config(self):
        import strategies.dual_moving_average_adaptive_filter as package

        self.assertEqual(
            package.__all__,
            ["DualMovingAverageAdaptiveFilter", "DualMovingAverageAdaptiveFilterConfig"],
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dual_moving_average_adaptive_filter import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
CLS = DualMovingAverageAdaptiveFilter
INSTRUMENT = "BTCUSDT-PERP.BINANCE"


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
    return DualMovingAverageAdaptiveFilterConfig(**cfg)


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
    # Legacy fixed 1 BTC at the 63924.6 median close on 1000000 USDT.
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction == pytest.approx(63924.6)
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


def _risk_stub(*, long=True, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    holder = {"positions": positions if open_positions is None else open_positions, "long": long,
              "pending": pending}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: holder["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        _exit_pending=False,
        _has_pending=lambda: holder["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_risk_step", "_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, holder


def test_stop_loss_from_actual_fill_latches_reduce_only_close_until_flat():
    stub, calls, holder = _risk_stub(avg_px_open=100.0)
    assert stub._risk_step(97.01) is False and calls == []
    assert stub._risk_step(97.0) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    holder.update(long=False, positions=[], pending=True)
    assert stub._risk_step(120.0) is True and stub._exit_pending is True
    assert ("close", INSTRUMENT, True) not in calls[2:]
    holder["pending"] = False
    assert stub._risk_step(120.0) is False and stub._exit_pending is False


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _risk_stub(open_positions=[])
    assert stub._risk_step(100.0) is True
    assert ("close", INSTRUMENT, True) in calls


def test_entry_blocked_while_exit_latch_in_progress():
    stub, calls, holder = _risk_stub(avg_px_open=100.0)
    entries = []
    stub._enter_long = lambda price: entries.append(price)
    stub._risk_step(90.0)
    holder.update(long=False, positions=[], pending=True)
    assert stub._risk_step(120.0) is True
    assert entries == []


def test_entry_path_uses_managed_sizing_only():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        _quantity=lambda price: None,
        submit_order=lambda order: submitted.append(order),
        order_factory=None,
    )
    CLS._enter_long(stub, 100.0)
    assert submitted == []


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.05},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))
