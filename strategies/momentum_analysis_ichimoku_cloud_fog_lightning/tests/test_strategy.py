from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.momentum_analysis_ichimoku_cloud_fog_lightning import __all__
from strategies.momentum_analysis_ichimoku_cloud_fog_lightning.strategy import (
    MomentumAnalysisIchimokuCloudFogLightningStrategy,
    MomentumAnalysisIchimokuCloudFogLightningStrategyConfig,
    ichimoku_actions,
)


class IchimokuActionsTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = MomentumAnalysisIchimokuCloudFogLightningStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            conversion_period=9,
            base_period=26,
            lagging_span_2_period=52,
            displacement=26,
            stop_loss_percent=1.5,
            take_profit_percent=1.0,
        )
        self.assertEqual(config.conversion_period, 9)
        self.assertEqual(config.base_period, 26)
        self.assertEqual(config.lagging_span_2_period, 52)
        self.assertEqual(config.displacement, 26)
        self.assertEqual(config.stop_loss_percent, 1.5)
        self.assertEqual(config.take_profit_percent, 1.0)

    def test_long_entry_requires_fresh_cross_and_both_cloud_edges(self) -> None:
        values = [10.0] * 78
        highs = values + [12.0]
        lows = values + [12.0]
        closes = values + [12.0]
        actions = ichimoku_actions(
            highs=highs,
            lows=lows,
            closes=closes,
            conversion_period=2,
            base_period=3,
            lagging_span_2_period=4,
            displacement=2,
        )
        self.assertTrue(actions.enter_long)
        self.assertTrue(actions.exit_short)
        self.assertFalse(actions.enter_short)

    def test_short_entry_preserves_source_direction(self) -> None:
        values = [10.0] * 78
        highs = values + [8.0]
        lows = values + [8.0]
        closes = values + [8.0]
        actions = ichimoku_actions(
            highs=highs,
            lows=lows,
            closes=closes,
            conversion_period=2,
            base_period=3,
            lagging_span_2_period=4,
            displacement=2,
        )
        self.assertTrue(actions.enter_short)
        self.assertTrue(actions.exit_long)
        self.assertFalse(actions.enter_long)

    def test_signal_requires_displaced_cloud_warmup(self) -> None:
        values = [10.0] * 77
        actions = ichimoku_actions(
            highs=values,
            lows=values,
            closes=values,
            conversion_period=9,
            base_period=26,
            lagging_span_2_period=52,
            displacement=26,
        )
        self.assertEqual(
            (actions.enter_long, actions.exit_long, actions.enter_short, actions.exit_short),
            (False, False, False, False),
        )

    def test_cloud_breach_exits_without_a_cross(self) -> None:
        values = [10.0] * 78
        actions = ichimoku_actions(
            highs=values,
            lows=values,
            closes=values[:-1] + [9.0],
            conversion_period=9,
            base_period=26,
            lagging_span_2_period=52,
            displacement=26,
        )
        self.assertTrue(actions.exit_long)
        self.assertFalse(actions.enter_short)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        MomentumAnalysisIchimokuCloudFogLightningStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertTrue(strategy["bar_type"].startswith(strategy["instrument_id"] + "-"))

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [
            MomentumAnalysisIchimokuCloudFogLightningStrategy,
            MomentumAnalysisIchimokuCloudFogLightningStrategyConfig,
        ]
        self.assertEqual(
            __all__,
            [
                "MomentumAnalysisIchimokuCloudFogLightningStrategy",
                "MomentumAnalysisIchimokuCloudFogLightningStrategyConfig",
            ],
        )
        self.assertEqual(
            sum(
                isinstance(item, type)
                and issubclass(item, StrategyConfig)
                and item is not StrategyConfig
                for item in exported
            ),
            1,
        )
        self.assertEqual(
            sum(
                isinstance(item, type)
                and issubclass(item, Strategy)
                and item is not Strategy
                for item in exported
            ),
            1,
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.momentum_analysis_ichimoku_cloud_fog_lightning import strategy as _module
from strategies.momentum_analysis_ichimoku_cloud_fog_lightning.strategy import MomentumAnalysisIchimokuCloudFogLightningStrategy as _Strategy
from strategies.momentum_analysis_ichimoku_cloud_fog_lightning.strategy import MomentumAnalysisIchimokuCloudFogLightningStrategyConfig as _Config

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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "momentum-analysis-ichimoku-cloud-fog-lightning"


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
    {'order_fraction': 1.0, 'max_total_exposure_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_percent': 0.05},
    {'stop_loss_percent': 100.0},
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
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_percent"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch, reversal ---------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.momentum_analysis_ichimoku_cloud_fog_lightning.strategy import IchimokuActions as _Actions

_INSTRUMENT = "X.BINANCE"


def _istub(*, long=False, short=False, avg=100.0, record=True, pending=False, entry=None):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT,
                 "bar_type": "BT"})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), _bars=[],
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _pending_side=None, _entry_price=entry, _last_price=None,
        _short_open_bar_seen=False,
    )
    stub._enter = lambda side, price: calls.append(("enter", side))
    for name in ("on_bar", "_rebuild_entry_price", "_risk_exit_triggered", "_latch_exit", "_is_flat",
                 "_has_active_orders", "_enter_or_reverse", "on_position_closed"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _ibar(high=100.5, low=99.5, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _run(stub, actions=None, bar=None):
    stub._actions = lambda: actions or _Actions()
    stub.on_bar(bar or _ibar())


def test_flat_enter_long():
    stub, calls, _ = _istub()
    _run(stub, _Actions(enter_long=True))
    assert calls == [("enter", _Side.BUY)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _istub(short=True, entry=100.0)
    stub._short_open_bar_seen = False
    _run(stub, _Actions(enter_long=True))
    assert calls[0] == ("close", True) and stub._pending_side == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._pending_side = _Side.BUY
    state.update(long=False, short=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY)


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _istub(long=True, entry=100.0)
    _run(stub, bar=_ibar(low=98.51))
    assert calls == []
    _run(stub, _Actions(enter_long=True), _ibar(low=98.5))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    _run(stub, _Actions(enter_long=True))
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _Actions(enter_long=True))
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_closed_on_second_completed_bar():
    stub, calls, _ = _istub(short=True, entry=100.0)
    _run(stub)
    assert calls == []
    _run(stub)
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _istub(long=True, record=False)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _istub(long=True, avg=200.0)
    _run(stub, bar=_ibar(high=200.5, low=197.01, close=199.0))
    assert calls == [] and stub._entry_price == 200.0
    _run(stub, bar=_ibar(high=200.5, low=197.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _istub(pending=True)
    _run(stub, _Actions(enter_long=True))
    assert calls == []
