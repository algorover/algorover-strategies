import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.double_vwap_oscillation_breakthrough import (
    DoubleVwapOscillationBreakthrough,
    DoubleVwapOscillationBreakthroughConfig,
)
from strategies.double_vwap_oscillation_breakthrough.strategy import (
    _AnchoredVwap,
    _SignalState,
    entry_signals,
    trailing_stop,
)


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DoubleVwapOscillationBreakthroughConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            inner_multiplier=1.0,
            outer_multiplier=2.0,
            adx_smoothing=14,
            di_length=14,
            adx_threshold=40.0,
            stop_loss_percent=2.0,
            take_profit_percent=6.0,
            long_entry_limit_lookback=1,
            short_entry_limit_lookback=1,
            start_trailing_after_percent=3.0,
            trail_behind_percent=2.0,
            enable_ema_filter=True,
            ema_filter_length=300,
        )
        strategy = DoubleVwapOscillationBreakthrough(config)
        self.assertEqual(config.anchor_period, "Session")
        self.assertEqual(config.vwap_source, "close")
        self.assertIsInstance(strategy, DoubleVwapOscillationBreakthrough)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = DoubleVwapOscillationBreakthroughConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_discovery_resolves_exact_classes(self) -> None:
        descriptor = resolve_strategy(
            "double_vwap_oscillation_breakthrough",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(descriptor.config_cls, DoubleVwapOscillationBreakthroughConfig)
        self.assertIs(descriptor.strategy_cls, DoubleVwapOscillationBreakthrough)

    def test_volume_weighted_deviation_and_anchor_reset(self) -> None:
        vwap = _AnchoredVwap()
        self.assertEqual(vwap.update(10.0, 1.0, (2026, 8, 19)), (10.0, 0.0))
        mean, deviation = vwap.update(20.0, 3.0, (2026, 8, 19))
        self.assertAlmostEqual(mean, 17.5)
        self.assertAlmostEqual(deviation, 4.3301270189)
        self.assertEqual(vwap.update(30.0, 2.0, (2026, 8, 20)), (30.0, 0.0))

    def test_band_reentry_preserves_source_direction(self) -> None:
        long_state = _SignalState(
            low=95.0,
            high=104.0,
            close=101.0,
            lower_outer=100.0,
            upper_outer=110.0,
            previous_low=101.0,
            previous_high=108.0,
            previous_lower_outer=100.0,
            previous_upper_outer=110.0,
            adx=20.0,
            ema=99.0,
        )
        self.assertEqual(entry_signals(long_state, adx_threshold=40.0, ema_filter_enabled=True), (True, False))
        short_state = _SignalState(
            low=96.0,
            high=112.0,
            close=105.0,
            lower_outer=90.0,
            upper_outer=110.0,
            previous_low=95.0,
            previous_high=109.0,
            previous_lower_outer=90.0,
            previous_upper_outer=110.0,
            adx=20.0,
            ema=106.0,
        )
        self.assertEqual(entry_signals(short_state, adx_threshold=40.0, ema_filter_enabled=True), (False, True))

    def test_trailing_stop_activates_after_source_threshold(self) -> None:
        self.assertEqual(
            trailing_stop(
                is_long=True,
                entry_price=100.0,
                run_up=102.0,
                stop_loss_fraction=0.02,
                start_trailing_fraction=0.03,
                trail_fraction=0.02,
            ),
            98.0,
        )
        self.assertAlmostEqual(
            trailing_stop(
                is_long=True,
                entry_price=100.0,
                run_up=110.0,
                stop_loss_fraction=0.02,
                start_trailing_fraction=0.03,
                trail_fraction=0.02,
            ),
            107.8,
        )



# --- Strategy Refactor V3 contract (shared G07 block) ------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.double_vwap_oscillation_breakthrough import strategy as _strategy_module  # noqa: E402

_PKG = _Path(__file__).resolve().parents[1]
_STRATEGY = _strategy_module.DoubleVwapOscillationBreakthrough
_CONFIG = _strategy_module.DoubleVwapOscillationBreakthroughConfig
_SIZING = "_quantity"
_SLUG = "double-vwap-oscillation-breakthrough"


def _preset() -> dict:
    return _json.loads((_PKG / "configs/default.json").read_text())


def _manifest() -> dict:
    return _json.loads((_PKG / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_STRATEGY, _SIZING)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=10.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG == _manifest()["slug"]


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
    tree = _ast.parse((_PKG / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_percent": 100.0}, {"anchor_period": "Day"}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _STRATEGY(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _STRATEGY(_config())
    c = strategy.config
    manifest = _manifest()
    profile = manifest["execution_profile"]
    venues = [*preset["backtest"]["venues"].values(),
              *[v for variant in preset["backtest"].get("venue_variants", {}).values()
                for v in variant["venues"].values()]]
    for venue in venues:
        assert c.initial_capital == venue["starting_balance"]
        assert c.leverage == venue["default_leverage"]
    assert c.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage * c.order_fraction
    assert c.initial_capital * c.leverage * c.order_fraction == pytest.approx(95000.0)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name, definition in definitions.items():
        if "stop" in name and definition["value_type"] == "number":
            bounds = definition.get("constraints", {})
            assert bounds.get("minimum", 0) > 0 or bounds.get("exclusive_minimum", -1) >= 0, name
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds



from types import MethodType as _MethodType  # noqa: E402

from nautilus_trader.model.enums import OrderSide as _OrderSide  # noqa: E402

_IID = "SOLUSDT-PERP.BINANCE"
_BAR = _BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False), entry_price=100.0,
              should_exit=False):
    calls = []
    state = {"positions": [object()] if (long or short) else []}
    stub = _NS(
        id="S-1", signal_bar_type=_BAR, instrument=object(),
        config=_NS(instrument_id=_IID),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _entry_price=entry_price if (long or short) else 0.0,
        _long_closes=[99.5], _short_closes=[100.5],
        _advance=lambda bar: (*signals, 90.0, 110.0),
        _should_exit=lambda bar, **kw: should_exit,
        _reset_position_state=lambda: calls.append(("reset",)),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, limit, ref: calls.append(("enter", side, limit, ref)),
    )
    for name in ("_latch_exit", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_STRATEGY, name), stub))
    return stub, calls, state


def _market_bar(close=100.0):
    return _NS(bar_type=_BAR, close=_NS(as_double=lambda: close))


def test_v3_flat_signal_places_limit_entry_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=(True, False))
    _STRATEGY.on_bar(stub, _market_bar())
    assert calls == [("reset",), ("enter", _OrderSide.BUY, 99.5, 100.0)]
    stub, calls, _ = _bar_stub(signals=(False, True))
    _STRATEGY.on_bar(stub, _market_bar())
    assert calls[-1] == ("enter", _OrderSide.SELL, 100.5, 100.0)


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    _STRATEGY.on_bar(stub, _market_bar())
    assert calls == [("close", _IID, True)]
    assert stub._deferred_entry == (_OrderSide.BUY, 99.5, 100.0)
    state["positions"] = []
    _STRATEGY.on_position_closed(stub, _NS(instrument_id=_IID))
    assert calls[-1] == ("enter", _OrderSide.BUY, 99.5, 100.0)
    assert stub._deferred_entry is None


def test_v3_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True))
    _STRATEGY.on_bar(stub, _market_bar())
    _STRATEGY.on_position_closed(stub, _NS(instrument_id=_IID))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signals=(False, True))
    _STRATEGY.on_bar(stub2, _market_bar())
    state2["positions"] = []
    stub2._has_pending = lambda: True
    _STRATEGY.on_position_closed(stub2, _NS(instrument_id=_IID))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_v3_source_stop_exit_cancels_and_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True), should_exit=True)
    _STRATEGY.on_bar(stub, _market_bar())
    assert calls == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_position_without_entry_reference_is_closed():
    stub, calls, _ = _bar_stub(long=True, entry_price=0.0)
    _STRATEGY.on_bar(stub, _market_bar())
    assert calls == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    _STRATEGY.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _STRATEGY.on_bar(stub, _market_bar())
    assert stub._exit_pending is False and calls[-1] == ("enter", _OrderSide.BUY, 99.5, 100.0)


def test_v3_source_loss_exit_is_reachable_from_trailing_stop():
    long_stop = trailing_stop(is_long=True, entry_price=100.0, run_up=100.0, stop_loss_fraction=0.02,
                              start_trailing_fraction=0.03, trail_fraction=0.02)
    short_stop = trailing_stop(is_long=False, entry_price=100.0, run_up=100.0, stop_loss_fraction=0.02,
                               start_trailing_fraction=0.03, trail_fraction=0.02)
    assert long_stop == pytest.approx(98.0) and short_stop == pytest.approx(102.0)


if __name__ == "__main__":
    unittest.main()
