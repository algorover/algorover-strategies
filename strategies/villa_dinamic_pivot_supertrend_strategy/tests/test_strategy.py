from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.villa_dinamic_pivot_supertrend_strategy.strategy import VillaDinamicPivotSupertrendSignal
from strategies.villa_dinamic_pivot_supertrend_strategy.strategy import VillaDinamicPivotSupertrendStrategyConfig
from strategies.villa_dinamic_pivot_supertrend_strategy.strategy import protective_exit_hit


def make_signal(**overrides) -> VillaDinamicPivotSupertrendSignal:
    """Return a signal helper with compact test periods unless overridden."""
    values = {
        "use_ema_filter": False,
        "use_dema_angle_filter": False,
        "use_dema_filter": False,
        "take_every_supertrend_signal": False,
        "stop_at_supertrend": True,
        "stop_loss_atr_multiplier": 2.5,
        "take_profit_atr_multiplier": 4.0,
        "dema_angle_threshold": 0.0,
        "dema_angle_lookback": 1,
        "pivot_period": 1,
        "pivot_atr_factor": 1.0,
        "pivot_atr_period": 1,
        "dema_length": 2,
        "ema1_length": 2,
        "ema2_length": 3,
        "ema3_length": 4,
        "supertrend_atr_period": 1,
        "supertrend_multiplier": 1.0,
    }
    values.update(overrides)
    return VillaDinamicPivotSupertrendSignal(**values)


class SignalTest(unittest.TestCase):
    def test_pivot_is_confirmed_only_after_the_right_window_closes(self) -> None:
        signal = make_signal()
        signal.update(high=10.0, low=5.0, close=7.0)
        signal.update(high=12.0, low=6.0, close=8.0)
        self.assertIsNone(signal.center)
        signal.update(high=11.0, low=7.0, close=9.0)
        self.assertEqual(signal.center, 12.0)

    def test_protective_exit_preserves_both_directions(self) -> None:
        self.assertTrue(
            protective_exit_hit(side="LONG", high=105.0, low=94.0, stop_price=95.0, target_price=110.0),
        )
        self.assertTrue(
            protective_exit_hit(side="SHORT", high=106.0, low=90.0, stop_price=105.0, target_price=85.0),
        )
        self.assertFalse(
            protective_exit_hit(side="LONG", high=109.0, low=96.0, stop_price=95.0, target_price=110.0),
        )

    def test_explicit_config_uses_representable_fmz_defaults(self) -> None:
        config = VillaDinamicPivotSupertrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            use_ema_filter=False,
            use_dema_angle_filter=True,
            use_dema_filter=True,
            take_every_supertrend_signal=False,
            stop_at_supertrend=True,
            two_step_take_profit=False,
            move_stop=True,
            stop_loss_atr_multiplier=2.5,
            take_profit_atr_multiplier=4.0,
            two_step_quantity_percent=50,
            dema_angle_threshold=0.0,
            dema_angle_lookback=1,
            pivot_period=2,
            pivot_atr_factor=3.0,
            pivot_atr_period=9,
            dema_length=200,
            ema1_length=21,
            ema2_length=50,
            ema3_length=200,
            supertrend_atr_period=21,
            supertrend_multiplier=2.0,
        )
        self.assertEqual(config.pivot_atr_period, 9)
        self.assertEqual(config.dema_length, 200)
        self.assertEqual(config.supertrend_atr_period, 21)
        self.assertEqual(config.stop_loss_atr_multiplier, 2.5)
        self.assertEqual(config.take_profit_atr_multiplier, 4.0)


class PresetTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertGreater(strategy["warmup_days"], 0)
        VillaDinamicPivotSupertrendStrategyConfig(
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

from strategies.villa_dinamic_pivot_supertrend_strategy import strategy as _module
from strategies.villa_dinamic_pivot_supertrend_strategy.strategy import VillaDinamicPivotSupertrendStrategy as _Strategy
from strategies.villa_dinamic_pivot_supertrend_strategy.strategy import VillaDinamicPivotSupertrendStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "villa-dinamic-pivot-supertrend-strategy"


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
    {"stop_loss_atr_multiplier": 0.05},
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
    for stop in ("stop_loss_atr_multiplier",):
        assert definitions[stop]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour ----------------------------------------------------------------------

from strategies.villa_dinamic_pivot_supertrend_strategy.strategy import ActiveTrade as _Trade
from strategies.villa_dinamic_pivot_supertrend_strategy.strategy import SignalDecision as _Decision

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, decision=None, atr=2.0):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "decision": decision,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR, move_stop=False, stop_loss_atr_multiplier=2.5,
                   take_profit_atr_multiplier=4.0),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        signal=_NS(update=lambda **kw: live["decision"], breakeven_crossed=lambda **kw: False,
                   exit_atr=_NS(value=atr)),
        active_trade=None, _exit_pending=False,
        _has_pending_orders=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    stub._enter = lambda decision, entry_price: calls.append(("enter", decision.side, entry_price))
    for name in ("_latch_exit", "_rebuild_trade", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _run(stub, bar):
    _Strategy._process_bar(stub, bar, allow_orders=True)


def test_flat_decision_enters_and_position_blocks_new_entry():
    stub, calls, _ = _stub(decision=_Decision("LONG", 95.0, 108.0))
    _run(stub, _mbar())
    assert calls == [("enter", "LONG", 100.0)]
    stub, calls, _ = _stub(long=True, decision=_Decision("SHORT", 105.0, 92.0))
    stub.active_trade = _Trade("LONG", 100.0, 95.0, 108.0)
    _run(stub, _mbar())
    assert calls == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, decision=_Decision("LONG", 95.0, 108.0))
    _run(stub, _mbar())
    assert calls == []


def test_source_stop_latches_reduce_only_close_until_flat():
    stub, calls, live = _stub(long=True, decision=_Decision("LONG", 95.0, 108.0))
    stub.active_trade = _Trade("LONG", 100.0, 95.0, 108.0)
    _run(stub, _mbar(low=95.01))
    assert calls == []
    _run(stub, _mbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending and stub.active_trade is None
    live.update(long=False, positions=[], pending=True)
    _run(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    live["decision"] = None
    _run(stub, _mbar())
    assert not stub._exit_pending


def test_short_target_exit():
    stub, calls, _ = _stub(short=True)
    stub.active_trade = _Trade("SHORT", 100.0, 105.0, 92.0)
    _run(stub, _mbar(low=92.0, high=99.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_atr_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0, atr=2.0)
    _run(stub, _mbar(high=201.0, low=195.5, close=199.0))
    assert calls == []
    assert stub.active_trade == _Trade("LONG", 200.0, 195.0, 208.0)
    _run(stub, _mbar(high=201.0, low=195.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_without_atr_or_record_closes():
    stub, calls, _ = _stub(long=True, atr=None)
    _run(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    stub, calls, _ = _stub(short=True, record=False)
    _run(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_fixed_quantity_mapping_matches_median_close():
    cfg = _v3_preset()["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(1.0 * 75.13)


if __name__ == "__main__":
    unittest.main()
