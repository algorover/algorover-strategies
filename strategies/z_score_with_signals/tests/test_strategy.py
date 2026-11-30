from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.z_score_with_signals import __all__
from strategies.z_score_with_signals.strategy import SourceZScore
from strategies.z_score_with_signals.strategy import ZScoreWithSignalsStrategy
from strategies.z_score_with_signals.strategy import ZScoreWithSignalsStrategyConfig
from strategies.z_score_with_signals.strategy import signal_direction


class SourceZScoreTest(unittest.TestCase):
    def test_uses_separate_population_deviations_for_high_and_low(self) -> None:
        indicator = SourceZScore(lookback_period=3)
        indicator.update(1.0, 2.0)
        indicator.update(2.0, 4.0)
        indicator.update(3.0, 8.0)
        high_deviation = (2.0 / 3.0) ** 0.5
        low_deviation = (56.0 / 9.0) ** 0.5
        expected = ((3.0 - 2.0) / high_deviation + (8.0 - 14.0 / 3.0) / low_deviation) / 2.0
        self.assertAlmostEqual(indicator.value or 0.0, expected)

    def test_waits_for_full_lookback(self) -> None:
        indicator = SourceZScore(lookback_period=3)
        indicator.update(1.0, 1.0)
        indicator.update(2.0, 2.0)
        self.assertIsNone(indicator.value)

    def test_zero_deviation_does_not_emit_a_signal(self) -> None:
        indicator = SourceZScore(lookback_period=2)
        indicator.update(1.0, 1.0)
        indicator.update(1.0, 1.0)
        self.assertIsNone(indicator.value)


class SourceSignalTest(unittest.TestCase):
    def test_preserves_source_direction_and_strict_boundaries(self) -> None:
        self.assertEqual(signal_direction(-2.51, 2.5), 1)
        self.assertEqual(signal_direction(2.51, 2.5), -1)
        self.assertEqual(signal_direction(-2.5, 2.5), 0)
        self.assertEqual(signal_direction(2.5, 2.5), 0)
        self.assertEqual(signal_direction(None, 2.5), 0)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        self.assertEqual(
            __all__,
            ["ZScoreWithSignalsStrategyConfig", "ZScoreWithSignalsStrategy"],
        )
        self.assertTrue(issubclass(ZScoreWithSignalsStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(ZScoreWithSignalsStrategy, Strategy))

    def test_source_defaults_are_available_through_explicit_config(self) -> None:
        config = ZScoreWithSignalsStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.lookback_period, 500)
        self.assertEqual(config.threshold, 2.5)
        self.assertEqual(config.warmup_days, 21)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = ZScoreWithSignalsStrategyConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            },
        )
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24, config.lookback_period)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.z_score_with_signals import strategy as _module
from strategies.z_score_with_signals.strategy import ZScoreWithSignalsStrategy as _Strategy
from strategies.z_score_with_signals.strategy import ZScoreWithSignalsStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "z-score-with-signals"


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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: fixed 1 BTC at median close 63924.6 over 2026-05-22..2026-08-20, 100000 x leverage 10.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(63924.6 / 100000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- reversal, stop, restart and latch behaviour ----------------------------------

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close), ts_event=10)


def _stub(*, side=0, avg=100.0, record=True, pending=False, z=None, qty=1.5):
    calls = []
    live = {"side": side, "pending": pending, "z": z,
            "positions": [_NS(avg_px_open=avg)] if side and record else []}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(instrument_id=_INSTR, bar_type="BT", stop_loss_pct=_PCT, threshold=2.0),
        portfolio=_NS(is_net_long=lambda i: live["side"] == 1, is_net_short=lambda i: live["side"] == -1),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        z_score=_NS(update=lambda h, l: None),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: live["pending"],
        _qty=lambda price: calls.append(("size", price)) or qty,
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("enter", order["order_side"], order["quantity"])),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    for name in ("_stop_hit", "_latch_exit", "_current_side", "_submit_market_target", "_open"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    stub.z_score.value = z
    return stub, calls, live


def test_flat_extreme_opens_sized_position():
    stub, calls, _ = _stub(z=-3.0)
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("size", 100.0), ("enter", _Side.BUY, 1.5)]


def test_same_side_signal_never_adds():
    stub, calls, _ = _stub(side=1, z=-3.0)
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == []


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, live = _stub(side=1, z=3.0)
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("close", True)]  # no sizing while the old side is open
    assert stub._deferred_entry == (-1, 100.0)
    deferred = stub._deferred_entry
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert calls == [("close", True)]  # still long
    stub._deferred_entry = deferred
    live.update(side=0, positions=[], pending=True)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert calls == [("close", True)]  # pending order
    stub._deferred_entry = deferred
    live["pending"] = False
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert calls[-2:] == [("size", 100.0), ("enter", _Side.SELL, 1.5)]
    assert stub._deferred_entry is None


def test_deferred_entry_expires_with_its_bar():
    stub, calls, live = _stub(side=1, z=3.0, pending=False)
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    live["pending"] = True
    stub.z_score.value = None
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert stub._deferred_entry is None


def test_long_stop_from_actual_fill_latches_until_flat():
    stub, calls, live = _stub(side=1)
    _Strategy._process_bar(stub, _mbar(low=100.0 - _PCT + 0.01), allow_orders=True)
    assert calls == []
    _Strategy._process_bar(stub, _mbar(low=100.0 - _PCT), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(side=0, positions=[], pending=True)
    stub.z_score.value = -3.0
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    stub.z_score.value = None
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert not stub._exit_pending and not [c for c in calls if c[0] == "enter"]


def test_short_stop_uses_high_against_actual_fill():
    stub, calls, _ = _stub(side=-1)
    _Strategy._process_bar(stub, _mbar(high=100.0 + _PCT - 0.01), allow_orders=True)
    assert calls == []
    _Strategy._process_bar(stub, _mbar(high=100.0 + _PCT), allow_orders=True)
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(side=1, avg=200.0)
    _Strategy._process_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT + 0.5, close=199.0), allow_orders=True)
    assert calls == []
    _Strategy._process_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT, close=199.0), allow_orders=True)
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(side=-1, record=False)
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(side=1)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
