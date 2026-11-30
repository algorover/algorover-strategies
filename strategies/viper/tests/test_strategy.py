import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.viper.strategy import Viper, ViperConfig, _trailing_lock_pct


class PackageTests(unittest.TestCase):
    def test_config_constructs_and_resolves_bar_types(self):
        config = ViperConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
        )
        strategy = Viper(config)
        self.assertEqual(str(strategy.signal_bar_type), "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-INTERNAL")
        self.assertIsNotNone(strategy.composite_bar_type)

    def test_trailing_lock_ladder(self):
        self.assertIsNone(_trailing_lock_pct(5.0))
        self.assertEqual(_trailing_lock_pct(8.0), 0.0)
        self.assertEqual(_trailing_lock_pct(30.0), 52.0)
        self.assertEqual(_trailing_lock_pct(95.0), 86.0)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy("viper", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, Viper)
        self.assertIs(descriptor.config_cls, ViperConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.viper import strategy as _module
from strategies.viper.strategy import Viper as _Strategy
from strategies.viper.strategy import ViperConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "viper"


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG == _module.STRATEGY_SLUG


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
    assert event["strategy_slug"] == _SLUG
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
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_roe_pct": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    assert manifest["slug"] == _SLUG
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    for legacy in ("notional_fraction", "quantity", "trade_size"):
        assert legacy not in preset["strategy"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage * strategy.config.order_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop in ("stop_loss_roe_pct",):
        assert definitions[stop]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour ----------------------------------------------------------------------

_INSTR = "X-PERP.BINANCE"


@pytest.mark.parametrize("leverage,margin,expected", [(5.0, 14.0, 1.0), (4.0, 10.0, 0.4 / 0.7), (3.0, 7.0, 0.3)])
def test_tier_multiplier_keeps_legacy_notional_and_is_bounded(leverage, margin, expected, capsys):
    assert _Strategy._size_multiplier(leverage, margin) == pytest.approx(expected)
    stub = _sizing_stub()
    quantity = _size(stub, size_multiplier=_Strategy._size_multiplier(leverage, margin))
    event = _event(capsys)
    cfg = stub.config
    assert event["context"]["target_notional"] == pytest.approx(
        cfg.initial_capital * leverage * margin / 100.0)
    assert float(quantity) == pytest.approx(cfg.initial_capital * leverage * margin / 100.0 / 200.0, abs=0.01)
    assert _Strategy._size_multiplier(50.0, 100.0) == 1.0


def _stub(*, long=True, flat=None, pending=False, entry_price=100.0, side=_Side.BUY, leverage=5.0):
    calls = []
    live = {"flat": (not long) if flat is None else flat, "pending": pending}
    stub = _NS(
        id="S-1", config=_NS(instrument_id=_INSTR, stop_loss_roe_pct=15.0, weak_peak_hours=24,
                             weak_peak_min_roe_pct=2.5),
        portfolio=_NS(is_flat=lambda i: live["flat"]),
        cache=_NS(positions_open=lambda **kw: []),
        log=_NS(info=lambda msg: None),
        _exit_pending=False, _entry_price=entry_price, _entry_side=side, _entry_leverage=leverage,
        _entry_ns=0, _peak_roe_pct=0.0,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    for name in ("_close_position", "_latch_exit", "_clear_entry_state", "_position_roe_pct",
                 "_average_entry_price", "_manage_open_position"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _bar(close):
    return _NS(close=_NS(as_double=lambda: close), ts_event=3_600_000_000_000)


def test_roe_stop_latches_reduce_only_close():
    stub, calls, _ = _stub()
    stub._manage_open_position(_bar(97.01), None)  # -2.99% x 5 = -14.95% ROE
    assert calls == []
    stub._manage_open_position(_bar(97.0), None)  # -15% ROE
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._entry_price is None


def test_short_roe_stop():
    stub, calls, _ = _stub(side=_Side.SELL, leverage=3.0)
    stub._manage_open_position(_bar(105.0), None)  # +5% x 3 = -15% ROE
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_entry_state_is_closed():
    stub, calls, _ = _stub(entry_price=None, side=None)
    stub._manage_open_position(_bar(100.0), None)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_latch_keeps_closing_until_flat_without_pending():
    stub, calls, live = _stub()
    assert stub._latch_exit(True) is True
    live.update(flat=True, pending=True)
    assert stub._latch_exit(False) is True and stub._exit_pending
    live["pending"] = False
    assert stub._latch_exit(False) is False and not stub._exit_pending
    assert calls.count(("close", True)) == 1


def test_enter_passes_bounded_tier_multiplier():
    seen = []
    stub = _NS(config=_NS(instrument_id=_INSTR), order_factory=_NS(market=lambda **kw: kw),
               submit_order=lambda order: seen.append(("submit", order["quantity"])),
               _entries_today=0)
    stub._size_multiplier = _Strategy._size_multiplier
    stub._qty = lambda price, multiplier: seen.append(("qty", price, multiplier)) or 1.5
    _Strategy._enter(stub, _Side.BUY, 100.0, 4.0, 10.0, 123)
    assert seen[0] == ("qty", 100.0, pytest.approx(0.4 / 0.7)) and seen[1] == ("submit", 1.5)
    assert stub._entry_leverage == 4.0 and stub._entries_today == 1
    stub._qty = lambda price, multiplier: None
    _Strategy._enter(stub, _Side.BUY, 100.0, 4.0, 10.0, 124)
    assert stub._entries_today == 1


if __name__ == "__main__":
    unittest.main()
