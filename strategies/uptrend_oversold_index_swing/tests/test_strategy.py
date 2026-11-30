from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.uptrend_oversold_index_swing.strategy import ScoreEngine
from strategies.uptrend_oversold_index_swing.strategy import UptrendOversoldIndexSwing
from strategies.uptrend_oversold_index_swing.strategy import UptrendOversoldIndexSwingConfig
from strategies.uptrend_oversold_index_swing.strategy import crossed_above
from strategies.uptrend_oversold_index_swing.strategy import entry_signal
from strategies.uptrend_oversold_index_swing.strategy import stop_price
from strategies.uptrend_oversold_index_swing.strategy import take_profit_hit


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-8-HOUR-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def source_default_config(**overrides) -> UptrendOversoldIndexSwingConfig:
    """Construct the representable FMZ defaults without using the preset file."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "signal_bar_spec": "8-HOUR-LAST-EXTERNAL",
        "trading_mode": "Oversold or Trend",
        "use_trailing_stop": True,
        "use_take_profit": True,
        "score_lookback_distance": 20,
        "leverage": 1.0,
        "risk_capital_pct": 3.0,
        "take_profit_factor": 1.2,
        "warmup_days": 14,
        "initial_capital": 50000.0,
        "order_fraction": 1.0,
    }
    values.update(overrides)
    return UptrendOversoldIndexSwingConfig(**values)


class UptrendOversoldIndexSwingTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = UptrendOversoldIndexSwing(source_default_config())
        self.assertEqual(strategy.config.trading_mode, "Oversold or Trend")
        self.assertTrue(strategy.config.use_trailing_stop)
        self.assertTrue(strategy.config.use_take_profit)
        self.assertEqual(strategy.config.score_lookback_distance, 20)
        self.assertEqual(float(strategy.config.leverage), 1.0)
        self.assertEqual(float(strategy.config.risk_capital_pct), 3.0)
        self.assertEqual(float(strategy.config.take_profit_factor), 1.2)

    def test_invalid_source_parameters_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            UptrendOversoldIndexSwing(source_default_config(trading_mode="Trend"))
        with self.assertRaises(ValueError):
            UptrendOversoldIndexSwing(source_default_config(risk_capital_pct=100.0))
        with self.assertRaises(ValueError):
            UptrendOversoldIndexSwing(source_default_config(order_fraction=1.1))
        with self.assertRaises(ValueError):
            UptrendOversoldIndexSwing(source_default_config(warmup_days=13))

    def test_crossovers_preserve_both_long_entry_paths(self) -> None:
        self.assertTrue(crossed_above(0.99, 1.01))
        self.assertFalse(crossed_above(1.01, 1.02))
        self.assertTrue(
            entry_signal(
                previous_oversold_ratio=0.99,
                oversold_ratio=1.01,
                previous_trend_ratio=1.01,
                trend_ratio=0.99,
                trading_mode="Oversold or Trend",
            ),
        )
        self.assertTrue(
            entry_signal(
                previous_oversold_ratio=None,
                oversold_ratio=None,
                previous_trend_ratio=None,
                trend_ratio=None,
                trading_mode="Always Buy",
            ),
        )

    def test_score_engine_returns_reciprocal_ratios_after_warmup(self) -> None:
        engine = ScoreEngine(20)
        result = (None, None)
        for close in range(100, 150):
            result = engine.update(float(close))
        oversold_ratio, trend_ratio = result
        self.assertIsNotNone(oversold_ratio)
        self.assertIsNotNone(trend_ratio)
        self.assertAlmostEqual(float(oversold_ratio) * float(trend_ratio), 1.0)

    def test_stop_and_take_profit_match_fmz_formulas(self) -> None:
        initial_stop = stop_price(
            previous_stop=0.0,
            bar_high=100.0,
            entry_price=100.0,
            risk_capital_pct=3.0,
            leverage=1.0,
            use_trailing_stop=True,
        )
        self.assertAlmostEqual(initial_stop, 97.0)
        self.assertAlmostEqual(
            stop_price(
                previous_stop=initial_stop,
                bar_high=110.0,
                entry_price=100.0,
                risk_capital_pct=3.0,
                leverage=1.0,
                use_trailing_stop=True,
            ),
            106.7,
        )
        self.assertFalse(
            take_profit_hit(
                close=103.6,
                entry_price=100.0,
                risk_capital_pct=3.0,
                leverage=1.0,
                take_profit_factor=1.2,
                use_take_profit=True,
            ),
        )
        self.assertTrue(
            take_profit_hit(
                close=103.61,
                entry_price=100.0,
                risk_capital_pct=3.0,
                leverage=1.0,
                take_profit_factor=1.2,
                use_take_profit=True,
            ),
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = UptrendOversoldIndexSwingConfig(**strategy_values)
        strategy = UptrendOversoldIndexSwing(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(strategy.signal_bar_type, config.bar_type)
        self.assertGreater(payload["backtest"]["venues"]["BINANCE"]["starting_balance"], 0)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "uptrend_oversold_index_swing", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, UptrendOversoldIndexSwing)
        self.assertIs(descriptor.config_cls, UptrendOversoldIndexSwingConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.uptrend_oversold_index_swing import strategy as _module
from strategies.uptrend_oversold_index_swing.strategy import UptrendOversoldIndexSwing as _Strategy
from strategies.uptrend_oversold_index_swing.strategy import UptrendOversoldIndexSwingConfig as _Config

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
    assert event["strategy_slug"] == "uptrend-oversold-index-swing"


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
    {"risk_capital_pct": 0.05},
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
    assert profile["shorting_required"] is False
    # Source sizing mapping: source notional_fraction 1.0 at leverage 1.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == pytest.approx(47500.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["risk_capital_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- V3 stop, restart and latch behaviour ------------------------------------------

_INSTR = "X-PERP.BINANCE"
_RISK = _v3_preset()["strategy"]["risk_capital_pct"]


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close), ts_event=10**18)


def _stub(*, long=False, avg=100.0, record=True, pending=False, ratios=(None, None, None, None), entry_ref=0.0, stop=0.0):
    calls = []
    live = {"long": long, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if long and record else []}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type="BT",
        config=_NS(instrument_id=_INSTR, risk_capital_pct=_RISK, leverage=1.0, take_profit_factor=1.2,
                   use_take_profit=True, use_trailing_stop=True, trading_mode="Oversold or Trend"),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _update_scores=lambda close: ratios,
        _exit_pending=False, _deferred_entry=None, _locked_entry_day=None, _was_long=long,
        _active_stop=stop, _entry_reference=entry_ref,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter_long=lambda price, day: calls.append(("open", price)),
    )
    for name in ("_latch_exit", "_is_flat", "_manage_position", "_average_entry_price", "_reset_position_state"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _opens(calls):
    return [c for c in calls if c[0] == "open"]


def test_flat_crossover_enters_through_sizing_path():
    stub, calls, _ = _stub(ratios=(0.99, 1.01, None, None))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("open", 100.0)]


def test_trailing_stop_hit_latches_until_flat():
    stub, calls, live = _stub(long=True, entry_ref=100.0, stop=97.0)
    _Strategy.on_bar(stub, _mbar(low=97.01))
    assert calls == [] and stub._active_stop == 101.0 * (1 - _RISK / 100)
    _Strategy.on_bar(stub, _mbar(low=stub._active_stop))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True)
    stub._update_scores = lambda close: (0.99, 1.01, None, None)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _opens(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not _opens(calls)  # entry day locked after the stop


def test_take_profit_closes_reduce_only():
    stub, calls, _ = _stub(long=True, entry_ref=100.0, stop=50.0)
    _Strategy.on_bar(stub, _mbar(high=110.0, low=104.0, close=100.0 * (1 + _RISK / 100 * 1.2) + 0.01))
    assert calls == [("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    level = 200.0 * (1 - _RISK / 100)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=level + 0.01, close=200.0))
    assert calls == []
    stub2, calls2, _ = _stub(long=True, avg=200.0)
    _Strategy.on_bar(stub2, _mbar(high=201.0, low=level, close=200.0))
    assert calls2 == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, ratios=(0.99, 1.01, None, None))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.composite_bar_type = None
    stub._reset_state = lambda: None
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
