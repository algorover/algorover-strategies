from __future__ import annotations

import unittest

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy as NautilusStrategy

from strategies.low_scanner_strategy_crypto import LowScannerStrategyCrypto
from strategies.low_scanner_strategy_crypto import LowScannerStrategyCryptoConfig
from strategies.low_scanner_strategy_crypto.strategy import FOUR_HOURS_NS
from strategies.low_scanner_strategy_crypto.strategy import HOUR_NS
from strategies.low_scanner_strategy_crypto.strategy import LowScannerSignal
from strategies.low_scanner_strategy_crypto.strategy import crossed_above
from strategies.low_scanner_strategy_crypto.strategy import linear_regression
from strategies.low_scanner_strategy_crypto.strategy import pine_positive_round
from strategies.low_scanner_strategy_crypto.strategy import weighted_moving_average


class MathHelpersTest(unittest.TestCase):
    def test_weighted_moving_average_weights_the_newest_value_most(self) -> None:
        self.assertAlmostEqual(weighted_moving_average([1.0, 2.0, 3.0], 3), 14.0 / 6.0)

    def test_linear_regression_returns_the_newest_point_of_a_line(self) -> None:
        self.assertEqual(linear_regression([1.0, 3.0, 5.0, 7.0], 4), 7.0)

    def test_crossover_requires_a_new_strict_cross(self) -> None:
        self.assertTrue(crossed_above(2.0, 2.0, 3.0, 2.0))
        self.assertFalse(crossed_above(3.0, 2.0, 4.0, 2.0))

    def test_tick_distance_uses_positive_half_up_rounding(self) -> None:
        self.assertEqual(pine_positive_round(10.5), 11)


class SignalAggregationTest(unittest.TestCase):
    def test_fifteen_minute_input_finishes_four_hour_and_hourly_series(self) -> None:
        signal = LowScannerSignal(hma_length=24, hma_shift=1, linear_regression_length=25)
        quarter_hour = HOUR_NS // 4
        for index in range(1, 17):
            self.assertFalse(
                signal.update(
                    ts_event=index * quarter_hour,
                    open_price=float(index - 1),
                    close=float(index),
                ),
            )
        self.assertEqual(list(signal.hourly_closes), [4.0, 8.0, 12.0, 16.0])
        self.assertEqual(list(signal.four_hour_closes), [16.0])
        self.assertEqual(signal.last_four_hour_open, 0.0)
        self.assertEqual(16 * quarter_hour, FOUR_HOURS_NS)

    def test_hma3_becomes_available_after_both_wma_stages(self) -> None:
        signal = LowScannerSignal(hma_length=24, hma_shift=1, linear_regression_length=25)
        for hour in range(1, 25):
            signal._hour_close = float(hour)
            signal._finish_hour()
        self.assertIsNotNone(signal.hourly_hma3[-1])


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.low_scanner_strategy_crypto as package

        concrete_configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, NautilusStrategy) and value is not NautilusStrategy
        ]
        self.assertEqual(concrete_configs, [LowScannerStrategyCryptoConfig])
        self.assertEqual(concrete_strategies, [LowScannerStrategyCrypto])

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "low_scanner_strategy_crypto", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, LowScannerStrategyCrypto)
        self.assertIs(descriptor.config_cls, LowScannerStrategyCryptoConfig)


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

from strategies.low_scanner_strategy_crypto import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.LowScannerStrategyCrypto
CONFIG_CLS = strategy_module.LowScannerStrategyCryptoConfig
SIZE_METHOD = "_qty"
SLUG = "low-scanner-strategy-crypto"
LEGACY_NOTIONAL = 1.0
INVALID = [{"order_fraction": 1.0, "max_total_exposure_fraction": 0.9}, {"stop_loss_percent": 0.05},
           {"stop_loss_percent": 100.0}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_percent"]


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



# --- Entry gating, exit tranches and restart protection (stubbed engine) -------------
INSTRUMENT = "TEST-PERP.BINANCE"


class _Qty(float):
    def as_double(self):
        return float(self)


class _Factory:
    def __init__(self):
        self.count = 0

    def _order(self, kind, **kw):
        self.count += 1
        return SimpleNamespace(kind=kind, client_order_id=f"O-{self.count}", **kw)

    def market(self, **kw):
        return self._order("market", **kw)

    def limit(self, **kw):
        return self._order("limit", **kw)

    def stop_market(self, **kw):
        return self._order("stop", **kw)


def _stub(*, long=False, open_orders=False, positions=None, entry=True, qty=1.0):
    calls = []
    cfg = _preset()["strategy"]
    stub = SimpleNamespace(
        id="S-1", pending_entry=False, entry_order_id=None, exit_pairs={},
        config=SimpleNamespace(**{**cfg, "instrument_id": INSTRUMENT}),
        instrument=SimpleNamespace(
            price_increment=SimpleNamespace(as_double=lambda: 0.01),
            make_price=lambda value: round(value, 2),
            make_qty=lambda raw, round_down: _Qty(int(raw * 100) / 100),
        ),
        signal=SimpleNamespace(update=lambda **kw: entry, last_four_hour_open=50.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        cache=SimpleNamespace(positions_open=lambda **kw: positions or []),
        _has_open_orders=lambda: open_orders,
        _qty=lambda price: qty,
        order_factory=_Factory(),
        submit_order=lambda order: calls.append(order),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        log=SimpleNamespace(warning=lambda msg: None),
    )
    for name in ("_process_bar", "_submit_entry", "_restore_protection", "_submit_exits"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls


_BAR = SimpleNamespace(ts_event=0, open=SimpleNamespace(as_double=lambda: 50.0),
                       close=SimpleNamespace(as_double=lambda: 51.0))


def test_flat_signal_enters_at_four_hour_open_size():
    stub, calls = _stub()
    stub._process_bar(_BAR, allow_orders=True)
    assert [c.kind for c in calls] == ["market"] and calls[0].order_side == OrderSide.BUY
    assert stub.pending_entry is True and stub.entry_order_id == calls[0].client_order_id


def test_rejected_sizing_submits_nothing_and_keeps_entry_free():
    stub, calls = _stub(qty=None)
    stub._process_bar(_BAR, allow_orders=True)
    assert calls == [] and stub.pending_entry is False


def test_denied_entry_releases_pending_flag():
    stub, _ = _stub()
    stub._process_bar(_BAR, allow_orders=True)
    Strategy._release_entry(stub, stub.entry_order_id)
    assert stub.pending_entry is False


def test_signal_while_long_with_protection_does_not_add_exposure():
    stub, calls = _stub(long=True, open_orders=True)
    stub._process_bar(_BAR, allow_orders=True)
    assert calls == []


def test_exit_tranches_are_reduce_only_and_cover_full_quantity():
    stub, calls = _stub()
    stub._submit_exits(100.0, 1.03)
    stops = [c for c in calls if c.kind == "stop"]
    limits = [c for c in calls if c.kind == "limit"]
    assert len(stops) == len(limits) == 4
    assert all(o.reduce_only for o in stops + limits)
    assert sum(float(o.quantity) for o in stops) == pytest.approx(1.03)
    assert {o.trigger_price for o in stops} == {90.0}


def test_restart_long_without_orders_rebuilds_exits_from_average_entry():
    position = SimpleNamespace(avg_px_open=200.0, quantity=2.0)
    stub, calls = _stub(long=True, positions=[position], entry=False)
    stub._process_bar(_BAR, allow_orders=True)
    stops = [c for c in calls if c.kind == "stop"]
    assert len(stops) == 4 and {o.trigger_price for o in stops} == {180.0}
    assert sum(float(o.quantity) for o in stops) == pytest.approx(2.0)
    assert not [c for c in calls if getattr(c, "kind", None) == "market"]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls = _stub(long=True, positions=[], entry=True)
    stub._process_bar(_BAR, allow_orders=True)
    assert calls == [("close", INSTRUMENT, True)]


if __name__ == "__main__":
    unittest.main()
