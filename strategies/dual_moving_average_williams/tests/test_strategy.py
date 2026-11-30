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

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_williams import (
    DualMovingAverageWilliams,
    DualMovingAverageWilliamsConfig,
)
from strategies.dual_moving_average_williams import strategy as strategy_module
from strategies.dual_moving_average_williams.strategy import (
    DisplacedSmaState,
    EmaStanceState,
    WilliamsStanceState,
    combined_signal,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
CLS = DualMovingAverageWilliams
CONFIG_CLS = DualMovingAverageWilliamsConfig
SLUG = "dual-moving-average-williams"


class SignalHelperTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualMovingAverageWilliamsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            ema_length=14,
            long_length=13,
            medium_length=8,
            short_length=5,
            long_offset=8,
            medium_offset=5,
            short_offset=3,
            reverse=False,
            start_day=1,
            start_month=1,
            start_year=2005,
            warmup_days=1,
        )
        strategy = DualMovingAverageWilliams(config)
        self.assertEqual(strategy.config.ema_length, 14)
        self.assertEqual(strategy.config.long_offset, 8)
        self.assertFalse(strategy.config.reverse)

    def test_displaced_sma_returns_the_requested_historical_value(self):
        state = DisplacedSmaState(period=2, offset=1)
        self.assertIsNone(state.update(1.0))
        self.assertIsNone(state.update(3.0))
        self.assertEqual(state.update(5.0), 2.0)
        self.assertEqual(state.update(7.0), 4.0)

    def test_ema_stance_transitions_in_both_directions(self):
        state = EmaStanceState(period=3)
        self.assertEqual(state.update(10.5, 9.5, 10.0), 0)
        self.assertEqual(state.update(10.5, 9.5, 10.0), 0)
        self.assertEqual(state.update(10.5, 9.5, 10.0), -1)
        self.assertEqual(state.update(6.0, 4.0, 5.0), -1)
        self.assertEqual(state.update(6.0, 4.0, 5.0), 1)
        self.assertEqual(state.update(6.0, 4.0, 5.0), -1)

    def test_williams_stance_uses_median_price_and_persists(self):
        state = WilliamsStanceState(3, 2, 1, 1, 1, 1)
        self.assertEqual(state.update(2.0, 0.0, 1.0), 0)
        self.assertEqual(state.update(4.0, 2.0, 3.0), 0)
        self.assertEqual(state.update(6.0, 4.0, 5.0), 0)
        self.assertEqual(state.update(8.0, 6.0, 8.0), 1)
        self.assertEqual(state.update(7.0, 5.0, 6.0), 1)

    def test_combination_requires_agreement_and_preserves_reverse_option(self):
        self.assertEqual(combined_signal(1, 1), 1)
        self.assertEqual(combined_signal(-1, -1), -1)
        self.assertEqual(combined_signal(1, -1), 0)
        self.assertEqual(combined_signal(1, 1, reverse=True), -1)
        self.assertEqual(combined_signal(1, 1, after_start=False), 0)


class PackageContractTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        config = DualMovingAverageWilliamsConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(int(config.warmup_days) * 24, 21)
        self.assertFalse(payload["backtest"]["download"])

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dual_moving_average_williams",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMovingAverageWilliams)
        self.assertIs(descriptor.config_cls, DualMovingAverageWilliamsConfig)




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
        result = CLS._quantity(stub, 100.0)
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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert one == pytest.approx(expected, abs=0.01)
    assert two == pytest.approx(2 * expected, abs=0.01)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    stub._update_signal = lambda bar: stub.signal
    stub.signal = 0
    stub.signal_bar_type = BAR
    stub.instrument = object()
    for name in ("_stop_hit", "_latch_exit", "_risk_exit", "_close_position"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _market_bar(high, low, close):
    value = lambda x: SimpleNamespace(as_double=lambda: x)
    return SimpleNamespace(bar_type=BAR, high=value(high), low=value(low), close=value(close))


def test_opposite_agreement_closes_without_same_bar_entry():
    stub, calls, _ = _stub(short=True)
    stub.signal = 1
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_flat_agreement_enters_through_sizing_path_only_without_pending():
    stub, calls, _ = _stub()
    stub.signal = -1
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    stub2, calls2, _ = _stub(pending=True)
    stub2.signal = 1
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == []


def test_long_loss_stop_boundary_and_latch_blocks_entry():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    stub.signal = 1
    CLS.on_bar(stub, _market_bar(101.0, 95.01, 96.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_loss_stop_uses_actual_average_entry():
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    assert CLS._risk_exit(stub, 104.99, 99.0) is False
    assert CLS._risk_exit(stub, 105.0, 99.0) is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    assert CLS._risk_exit(stub, 101.0, 99.0) is True
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True)
    stub._exit_pending = True
    stub.signal = 1
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.01},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"start_month": 13},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction == pytest.approx(1.0 * 61.133 / 50000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
