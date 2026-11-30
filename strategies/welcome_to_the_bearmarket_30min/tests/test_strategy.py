from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.welcome_to_the_bearmarket_30min.strategy import BearMarketSignal
from strategies.welcome_to_the_bearmarket_30min.strategy import WelcomeToTheBearmarket30MinConfig
from strategies.welcome_to_the_bearmarket_30min.strategy import short_stop_hit
from strategies.welcome_to_the_bearmarket_30min.strategy import source_conditions


class SourceBehaviorTest(unittest.TestCase):
    def test_source_conditions_preserve_short_only_boolean_precedence(self) -> None:
        self.assertEqual(
            source_conditions(
                short_atr=True,
                long_atr=False,
                short_adx=True,
                long_adx=False,
                oversold_rsi=False,
                long_cloud=False,
                short_vwap_cross=False,
                long_vwap_cross=False,
            ),
            (True, False),
        )
        self.assertEqual(
            source_conditions(
                short_atr=False,
                long_atr=True,
                short_adx=False,
                long_adx=True,
                oversold_rsi=False,
                long_cloud=True,
                short_vwap_cross=True,
                long_vwap_cross=False,
            ),
            (True, True),
        )

    def test_close_conditions_and_short_stop_match_source_thresholds(self) -> None:
        _, close_condition = source_conditions(
            short_atr=True,
            long_atr=False,
            short_adx=True,
            long_adx=False,
            oversold_rsi=True,
            long_cloud=False,
            short_vwap_cross=False,
            long_vwap_cross=False,
        )
        self.assertTrue(close_condition)
        self.assertFalse(short_stop_hit(high=105.99, entry_price=100.0, stop_loss_pct=6.0))
        self.assertTrue(short_stop_hit(high=106.0, entry_price=100.0, stop_loss_pct=6.0))

    def test_pivot_requires_right_side_confirmation(self) -> None:
        signal = BearMarketSignal(
            pivot_period=1,
            atr_factor=10.0,
            atr_period=1,
            cloud_length=2,
            adx_mode="CLASSIC",
            adx_length=1,
            adx_threshold=14.0,
            rsi_length=2,
            rsi_vwap_length=2,
        )
        signal.update(high=10.0, low=5.0, close=7.0, volume=1.0, timestamp_ns=0)
        signal.update(high=12.0, low=6.0, close=8.0, volume=1.0, timestamp_ns=1)
        self.assertIsNone(signal.center)
        signal.update(high=11.0, low=7.0, close=9.0, volume=1.0, timestamp_ns=2)
        self.assertEqual(signal.center, 12.0)

    def test_explicit_config_uses_representable_fmz_defaults(self) -> None:
        config = WelcomeToTheBearmarket30MinConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            pivot_period=2,
            atr_factor=10.0,
            atr_period=14,
            cloud_length=2,
            adx_mode="CLASSIC",
            adx_length=17,
            adx_threshold=14.0,
            rsi_length=51,
            rsi_source="HIGH",
            rsi_vwap_length=22,
            stop_loss_pct=6.0,
        )
        self.assertEqual(config.pivot_period, 2)
        self.assertEqual(config.atr_factor, 10.0)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.cloud_length, 2)
        self.assertEqual(config.adx_length, 17)
        self.assertEqual(config.adx_threshold, 14.0)
        self.assertEqual(config.rsi_length, 51)
        self.assertEqual(config.rsi_vwap_length, 22)
        self.assertEqual(config.stop_loss_pct, 6.0)
        self.assertEqual(config.leverage, 3.0)


class PresetTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertGreater(strategy["warmup_days"], 0)
        WelcomeToTheBearmarket30MinConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.welcome_to_the_bearmarket_30min import strategy as _module
from strategies.welcome_to_the_bearmarket_30min.strategy import WelcomeToTheBearmarket30Min as _Strategy
from strategies.welcome_to_the_bearmarket_30min.strategy import WelcomeToTheBearmarket30MinConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "welcome-to-the-bearmarket-30min"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"adx_mode": "OTHER"}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.6393)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert not {"notional_fraction", "quantity"} & set(preset["strategy"])
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    if "stop_loss_pct" in definitions:
        assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour ----------------------------------------------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), volume=f(1.0), ts_event=0)


def _stub(*, short=False, long=False, avg=100.0, record=True, pending=False, signal=(False, False)):
    calls = []
    live = {"short": short, "long": long, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (short or long) and record else []}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(instrument_id=_INSTR, stop_loss_pct=6.0),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        signal=_NS(update=lambda **kw: live["signal"]),
        _exit_pending=False,
        _has_pending_orders=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter_short=lambda price: calls.append(("short", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _run(stub, bar):
    _Strategy._process_bar(stub, bar, allow_orders=True)


def test_flat_short_condition_enters_short():
    stub, calls, _ = _stub(signal=(True, False))
    _run(stub, _mbar(close=100.0))
    assert calls == [("short", 100.0)]


def test_short_does_not_add_and_close_condition_is_reduce_only():
    stub, calls, _ = _stub(short=True, signal=(True, False))
    _run(stub, _mbar())
    assert calls == []
    stub2, calls2, _ = _stub(short=True, signal=(True, True))
    _run(stub2, _mbar())
    assert calls2 == [("close", True)]


def test_stop_from_avg_px_open_latches_without_entry():
    stub, calls, live = _stub(short=True, avg=100.0, signal=(True, False))
    _run(stub, _mbar(high=105.99))
    assert calls == []
    _run(stub, _mbar(high=106.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(short=False, positions=[], pending=True)
    _run(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "short"]
    live["pending"] = False
    live["signal"] = (False, False)
    _run(stub, _mbar())
    assert not stub._exit_pending and not [c for c in calls if c[0] == "short"]


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _stub(short=True, avg=200.0)
    _run(stub, _mbar(high=211.99, low=199.0))
    assert calls == []
    _run(stub, _mbar(high=212.0, low=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_or_unexpected_long_is_closed():
    stub, calls, _ = _stub(short=True, record=False)
    _run(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    stub2, calls2, _ = _stub(long=True)
    _run(stub2, _mbar())
    assert calls2 == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry_and_historical_bars_never_trade():
    stub, calls, _ = _stub(pending=True, signal=(True, False))
    _run(stub, _mbar())
    stub2, calls2, _ = _stub(signal=(True, False))
    _Strategy._process_bar(stub2, _mbar(), allow_orders=False)
    assert calls == [] and calls2 == []


def test_entry_sizes_through_managed_qty():
    calls = []
    stub = _NS(config=_NS(instrument_id=_INSTR), _qty=lambda price: calls.append(("qty", price)) or None,
               submit_order=lambda order: calls.append(("submit",)))
    _Strategy._enter_short(stub, 100.0)
    assert calls == [("qty", 100.0)]


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(short=True)
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True)]


def test_order_fraction_matches_recorded_median_mapping():
    cfg = _v3_preset()["strategy"]
    assert cfg["order_fraction"] == pytest.approx(1.0 * 63939.3 / (cfg["initial_capital"] * cfg["leverage"]), abs=1e-4)
    # Per-order notional stays above the BTCUSDT-PERP venue minimum notional (50 USDT).
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] > 50.0


if __name__ == "__main__":
    unittest.main()
