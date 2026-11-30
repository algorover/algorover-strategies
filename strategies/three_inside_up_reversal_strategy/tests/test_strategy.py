from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.three_inside_up_reversal_strategy import ThreeInsideUpReversalStrategy
from strategies.three_inside_up_reversal_strategy import ThreeInsideUpReversalStrategyConfig
from strategies.three_inside_up_reversal_strategy.strategy import Candle
from strategies.three_inside_up_reversal_strategy.strategy import exit_reason
from strategies.three_inside_up_reversal_strategy.strategy import is_three_inside_up


class ThreeInsideUpSignalTests(unittest.TestCase):
    def test_detects_exact_fmz_pattern(self) -> None:
        first = Candle(open=110.0, high=112.0, low=98.0, close=100.0)
        second = Candle(open=102.0, high=109.0, low=101.0, close=108.0)
        third = Candle(open=105.0, high=113.0, low=104.0, close=111.0)

        self.assertTrue(is_three_inside_up(first, second, third))

    def test_rejects_equal_body_sizes(self) -> None:
        first = Candle(open=110.0, high=112.0, low=98.0, close=100.0)
        second = Candle(open=100.0, high=111.0, low=99.0, close=110.0)
        third = Candle(open=105.0, high=113.0, low=104.0, close=111.0)

        self.assertFalse(is_three_inside_up(first, second, third))

    def test_uses_second_open_not_second_close_for_third_open(self) -> None:
        first = Candle(open=110.0, high=112.0, low=98.0, close=100.0)
        second = Candle(open=102.0, high=109.0, low=101.0, close=108.0)
        third = Candle(open=103.0, high=113.0, low=102.0, close=111.0)

        self.assertTrue(is_three_inside_up(first, second, third))

    def test_rejects_third_close_not_above_first_open(self) -> None:
        first = Candle(open=110.0, high=112.0, low=98.0, close=100.0)
        second = Candle(open=102.0, high=109.0, low=101.0, close=108.0)
        third = Candle(open=105.0, high=110.0, low=104.0, close=110.0)

        self.assertFalse(is_three_inside_up(first, second, third))


class ThreeInsideUpExitTests(unittest.TestCase):
    def test_take_profit_uses_bar_low_and_has_priority(self) -> None:
        candle = Candle(open=100.0, high=121.0, low=79.0, close=100.0)

        self.assertEqual(exit_reason(candle, 100.0, 20.0, 20.0), "take_profit")

    def test_stop_loss_uses_bar_high(self) -> None:
        candle = Candle(open=100.0, high=120.0, low=81.0, close=110.0)

        self.assertEqual(exit_reason(candle, 100.0, 20.0, 20.0), "stop_loss")

    def test_returns_none_inside_thresholds(self) -> None:
        candle = Candle(open=100.0, high=119.99, low=80.01, close=100.0)

        self.assertIsNone(exit_reason(candle, 100.0, 20.0, 20.0))


class ThreeInsideUpPackageTests(unittest.TestCase):
    def test_package_exports_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(
            ThreeInsideUpReversalStrategyConfig.__name__,
            "ThreeInsideUpReversalStrategyConfig",
        )
        self.assertEqual(
            ThreeInsideUpReversalStrategy.__name__,
            "ThreeInsideUpReversalStrategy",
        )

    def test_fmz_defaults_construct_config_explicitly(self) -> None:
        config = ThreeInsideUpReversalStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            take_profit_points=20.0,
            stop_loss_points=20.0,
            warmup_days=1,
        )

        self.assertEqual(float(config.take_profit_points), 20.0)
        self.assertEqual(float(config.stop_loss_points), 20.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        config = json.loads((package_dir / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy = config["strategy"]
        market = config["backtest"]["markets"][0]

        InstrumentId.from_str(strategy["instrument_id"])
        BarType.from_str(strategy["bar_type"])
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertGreater(strategy["take_profit_points"], 0)
        self.assertGreater(strategy["stop_loss_points"], 0)
        self.assertGreaterEqual(strategy["warmup_days"], 1)

    def test_marketplace_slug_is_assigned(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        manifest = json.loads((package_dir / "marketplace.json").read_text(encoding="utf-8"))

        self.assertEqual(manifest["slug"], "three-inside-up-reversal-strategy")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.three_inside_up_reversal_strategy import strategy as _module
from strategies.three_inside_up_reversal_strategy.strategy import ThreeInsideUpReversalStrategy as _Strategy
from strategies.three_inside_up_reversal_strategy.strategy import ThreeInsideUpReversalStrategyConfig as _Config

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
    assert event["strategy_slug"] == "three-inside-up-reversal-strategy"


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


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_points": 0.001},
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
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: fixed quantity 1 SOL x SOLUSDT 1d median 75.065 (2026-05-22..2026-08-20) = 75.065 notional.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(100000 * 1 * 0.00075065)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_points"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- entry, stop, restart and latch behaviour ---------------------------------------

_INSTR = "X-PERP.BINANCE"
_C = _module.Candle
_SL = _v3_preset()["strategy"]["stop_loss_points"]
_PATTERN = [_C(110.0, 112.0, 98.0, 100.0), _C(102.0, 109.0, 101.0, 108.0)]


def _mbar(o=100.0, h=100.5, l=99.5, c=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", open=f(o), high=f(h), low=f(l), close=f(c))


def _stub(*, short=False, avg=100.0, record=True, pending=False, candles=(), reference=None):
    calls = []
    live = {"short": short, "pending": pending, "record": record,
            "positions": [_NS(avg_px_open=avg, is_short=True)] if short else []}
    stub = _NS(
        id="S-1", instrument=object(), _candles=list(candles), _reference_price=reference,
        config=_NS(instrument_id=_INSTR, bar_type="BT", take_profit_points=20.0, stop_loss_points=_SL),
        portfolio=_NS(is_flat=lambda i: not live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"] if live["record"] else [],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False,
        log=_NS(info=lambda m: None),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter_short=lambda price: calls.append(("open", price)),
    )
    for name in ("_latch_exit", "_has_pending", "_close_position", "_clear_position_state", "_can_enter",
                 "_append_candle"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    stub._to_candle = _Strategy._to_candle
    return stub, calls, live


def test_pattern_opens_short_through_sizing_path():
    stub, calls, _ = _stub(candles=_PATTERN)
    _Strategy.on_bar(stub, _mbar(105.0, 113.0, 104.0, 111.0))
    assert calls == [("open", 111.0)] and stub._reference_price == 111.0


def test_stop_from_reference_latches_reduce_only_close_until_flat():
    stub, calls, live = _stub(short=True, reference=100.0)
    _Strategy.on_bar(stub, _mbar(h=100.0 + _SL - 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(h=100.0 + _SL))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live["short"] = False
    live["positions"] = []
    live["pending"] = True
    stub._candles = list(_PATTERN)
    _Strategy.on_bar(stub, _mbar(105.0, 113.0, 104.0, 111.0))
    assert stub._exit_pending and not [c for c in calls if c[0] == "open"]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and stub._reference_price is None
    assert not [c for c in calls if c[0] == "open"]


def test_fill_backstop_when_reference_moved_up():
    stub, calls, _ = _stub(short=True, avg=100.0, reference=110.0)
    _Strategy.on_bar(stub, _mbar(h=100.0 + _SL))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_reference_from_avg_px_open():
    stub, calls, _ = _stub(short=True, avg=200.0, reference=None)
    _Strategy.on_bar(stub, _mbar(o=200.0, h=200.0 + _SL - 0.01, l=199.0, c=200.0))
    assert calls == [] and stub._reference_price == 200.0
    _Strategy.on_bar(stub, _mbar(o=200.0, h=200.0 + _SL, l=199.0, c=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(short=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_in_position_pattern_does_not_add():
    stub, calls, _ = _stub(short=True, candles=_PATTERN, reference=100.0)
    _Strategy.on_bar(stub, _mbar(105.0, 113.0, 104.0, 111.0))
    assert not [c for c in calls if c[0] == "open"] and stub._reference_price == 111.0


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(short=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
