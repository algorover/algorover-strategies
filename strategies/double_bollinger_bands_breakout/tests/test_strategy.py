from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide

from strategies.double_bollinger_bands_breakout.strategy import _DoubleBandState
from strategies.double_bollinger_bands_breakout.strategy import DoubleBollingerBandsBreakout
from strategies.double_bollinger_bands_breakout.strategy import DoubleBollingerBandsBreakoutConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class DoubleBollingerBandsBreakoutTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy("double_bollinger_bands_breakout", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, DoubleBollingerBandsBreakout)
        self.assertIs(descriptor.config_cls, DoubleBollingerBandsBreakoutConfig)

    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = DoubleBollingerBandsBreakoutConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
        )

        self.assertEqual(config.length, 100)
        self.assertEqual(config.inner_multiplier, 0.25)
        self.assertEqual(config.outer_multiplier, 1.5)
        self.assertEqual(config.take_profit_ticks, 0.0)
        self.assertEqual(config.stop_loss_ticks, 0.0)
        self.assertEqual(config.trailing_stop_points, 0.0)
        self.assertEqual(config.trailing_offset_ticks, 0.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(DoubleBollingerBandsBreakoutConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.length, 0)
        self.assertGreater(config.outer_multiplier, config.inner_multiplier)
        self.assertGreaterEqual(config.warmup_days * 96, 2 * config.length - 1)

    def test_double_band_state_uses_deviation_of_moving_average(self) -> None:
        state = _DoubleBandState(2, 0.5, 1.5)

        state.update(1.0)
        state.update(3.0)
        self.assertFalse(state.initialized)
        state.update(5.0)

        self.assertTrue(state.initialized)
        self.assertEqual(state.middle, 4.0)
        self.assertEqual(state.inner_upper, 4.5)
        self.assertEqual(state.inner_lower, 3.5)
        self.assertEqual(state.outer_upper, 5.5)
        self.assertEqual(state.outer_lower, 2.5)

    def test_signal_direction_and_band_slope_rules(self) -> None:
        common = {
            "previous_open": 100.0,
            "previous_close": 100.0,
            "previous_middle": 100.0,
            "previous_outer_upper": 105.0,
            "previous_outer_lower": 95.0,
            "current_middle": 100.0,
            "current_inner_upper": 102.0,
            "current_inner_lower": 98.0,
        }
        long_signal = DoubleBollingerBandsBreakout._signals(
            current_close=103.0,
            current_outer_upper=106.0,
            current_outer_lower=94.0,
            **common,
        )
        short_signal = DoubleBollingerBandsBreakout._signals(
            current_close=97.0,
            current_outer_upper=106.0,
            current_outer_lower=94.0,
            **common,
        )

        self.assertEqual(long_signal[0], OrderSide.BUY)
        self.assertEqual(short_signal[0], OrderSide.SELL)

    def test_exit_rules_use_current_outer_band_and_middle_cross(self) -> None:
        outer_exit = DoubleBollingerBandsBreakout._signals(
            previous_open=107.0,
            previous_close=104.0,
            previous_middle=100.0,
            previous_outer_upper=105.0,
            previous_outer_lower=95.0,
            current_close=105.0,
            current_middle=101.0,
            current_inner_upper=103.0,
            current_inner_lower=99.0,
            current_outer_upper=106.0,
            current_outer_lower=96.0,
        )
        middle_exit = DoubleBollingerBandsBreakout._signals(
            previous_open=100.0,
            previous_close=101.0,
            previous_middle=100.0,
            previous_outer_upper=105.0,
            previous_outer_lower=95.0,
            current_close=99.0,
            current_middle=100.0,
            current_inner_upper=102.0,
            current_inner_lower=98.0,
            current_outer_upper=105.0,
            current_outer_lower=95.0,
        )

        self.assertTrue(outer_exit[1])
        self.assertTrue(middle_exit[1])

    def test_marketplace_keeps_assigned_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        major, minor, patch = (int(part) for part in marketplace["version"].split("."))
        self.assertGreaterEqual((major, minor, patch), (2, 2, 1))

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.double_bollinger_bands_breakout import strategy as strategy_module
from strategies.double_bollinger_bands_breakout.strategy import DoubleBollingerBandsBreakout as CLS
from strategies.double_bollinger_bands_breakout.strategy import DoubleBollingerBandsBreakoutConfig as CFG

PACKAGE = _V3Path(__file__).resolve().parents[1]
BAR = _V3BarType.from_str("HYPEUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")
INSTRUMENT = str(BAR.instrument_id)


def _preset() -> dict:
    return _v3_json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _v3_json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return CFG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.001}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.000611)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    if 'stop_loss_pct':
        assert definitions['stop_loss_pct']["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _num(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close, open_=None, volume=1000.0):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=BAR, open=_num(open_), high=_num(high), low=_num(low),
                           close=_num(close), volume=_num(volume), ts_event=0)

def _bands_stub(*, long=False, short=False, pending=False, decision=(None, False, False),
                avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        bands=SimpleNamespace(initialized=True),
        _exit_pending=False, _deferred_entry=None,
        _update_state=lambda bar: decision,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_required", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_v3_reverse_closes_first_and_opens_only_after_flat():
    stub, calls, state = _bands_stub(short=True, decision=(OrderSide.BUY, False, False))
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bands_stub(short=True, decision=(OrderSide.BUY, False, False))
    CLS.on_bar(stub2, _market_bar(101.0, 95.0, 100.0))
    state2["positions"] = []
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls2[-1] == ("enter", OrderSide.BUY, 100.0)


def test_v3_source_exit_is_latched_reduce_only():
    stub, calls, _ = _bands_stub(long=True, decision=(None, True, False))
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)] and stub._exit_pending


def test_v3_stops_use_actual_average_entry():
    stub, calls, _ = _bands_stub(long=True)
    CLS.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, _ = _bands_stub(short=True)
    CLS.on_bar(stub2, _market_bar(109.99, 99.0, 105.0))
    assert calls2 == []
    CLS.on_bar(stub2, _market_bar(110.0, 99.0, 105.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bands_stub(pending=True, decision=(OrderSide.SELL, False, False))
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 95.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bands_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_v3_order_fraction_maps_fixed_quantity_at_recorded_median():
    cfg = _preset()["strategy"]
    assert cfg["order_fraction"] == pytest.approx(1.0 * 61.133 / (cfg["initial_capital"] * cfg["leverage"]), abs=1e-6)


if __name__ == "__main__":
    unittest.main()
