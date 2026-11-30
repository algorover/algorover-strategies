import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.triple_moving_average_trading_strategy import (
    TripleMovingAverageTradingStrategy,
    TripleMovingAverageTradingStrategyConfig,
)
from strategies.triple_moving_average_trading_strategy.strategy import (
    _TripleSmaSignals,
    _select_action,
)


class TripleMovingAverageTradingStrategyTests(unittest.TestCase):
    def test_fmz_source_defaults_are_preserved_by_explicit_config(self):
        config = TripleMovingAverageTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.ma1_period, 50)
        self.assertEqual(config.ma2_period, 100)
        self.assertEqual(config.ma3_period, 200)
        self.assertTrue(config.trade_ma12_crosses)
        self.assertTrue(config.trade_ma13_crosses)
        self.assertTrue(config.trade_ma23_crosses)
        self.assertEqual(config.take_profit_percent, 30.0)
        self.assertEqual(config.stop_loss_percent, 15.0)

    def test_signal_helper_detects_source_cross_direction(self):
        signals = _TripleSmaSignals(1, 2, 3)

        outputs = [signals.update(close) for close in (1.0, 2.0, 3.0, 0.0, 10.0)]

        self.assertEqual(outputs[3]["ma12"], (False, True))
        self.assertEqual(outputs[4]["ma12"], (True, False))
        self.assertEqual(outputs[4]["ma13"], (True, False))
        self.assertEqual(outputs[4]["ma23"], (True, False))

    def test_pair_owned_crossunder_closes_only_its_entry(self):
        crosses = {
            "ma12": (False, False),
            "ma13": (False, True),
            "ma23": (False, False),
        }

        self.assertEqual(
            _select_action(crosses, ("ma12", "ma13", "ma23"), "ma13"),
            ("exit", "ma13"),
        )
        self.assertEqual(
            _select_action(crosses, ("ma12", "ma13", "ma23"), "ma12"),
            (None, "ma12"),
        )

    def test_first_enabled_crossover_wins_when_flat(self):
        crosses = {
            "ma12": (True, False),
            "ma13": (True, False),
            "ma23": (True, False),
        }

        self.assertEqual(
            _select_action(crosses, ("ma12", "ma13", "ma23"), None),
            ("enter", "ma12"),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_config = payload["strategy"]
        strategy_config = TripleMovingAverageTradingStrategyConfig(
            **{
                **raw_config,
                "instrument_id": InstrumentId.from_str(raw_config["instrument_id"]),
                "bar_type": BarType.from_str(raw_config["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(strategy_config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), market["bar_type"])
        self.assertEqual(strategy_config.bar_type.instrument_id, strategy_config.instrument_id)
        self.assertGreaterEqual(
            strategy_config.warmup_days * 24,
            max(
                strategy_config.ma1_period,
                strategy_config.ma2_period,
                strategy_config.ma3_period,
            ),
        )

    def test_local_discovery_resolves_exact_package_exports(self):
        descriptor = resolve_strategy("triple_moving_average_trading_strategy", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.config_cls, TripleMovingAverageTradingStrategyConfig)
        self.assertIs(descriptor.strategy_cls, TripleMovingAverageTradingStrategy)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.triple_moving_average_trading_strategy import strategy as _module
from strategies.triple_moving_average_trading_strategy.strategy import TripleMovingAverageTradingStrategy as _Strategy
from strategies.triple_moving_average_trading_strategy.strategy import TripleMovingAverageTradingStrategyConfig as _Config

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
    assert event["strategy_slug"] == "triple-moving-average-trading-strategy"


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
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_percent": 0.05},
    {"stop_loss_percent": 100.0},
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
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Legacy fixed trade_notional 10000 -> leverage 1 x order_fraction 0.1 of 100000.
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction == pytest.approx(10000.0)
    assert "trade_notional" not in preset["strategy"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_percent"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour ----------------------------------------------------------------------

_INSTR = "X-PERP.BINANCE"
_NO = {"ma12": (False, False), "ma13": (False, False), "ma23": (False, False)}
_UP = {"ma12": (True, False), "ma13": (False, False), "ma23": (False, False)}
_DOWN = {"ma12": (False, True), "ma13": (False, False), "ma23": (False, False)}


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def _stub(*, long=False, avg=100.0, record=True, pending=False, crosses=_NO, pair=None):
    calls = []
    live = {"long": long, "pending": pending, "crosses": crosses,
            "positions": [_NS(avg_px_open=avg)] if long and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR, stop_loss_percent=15.0, take_profit_percent=30.0),
        portfolio=_NS(is_net_long=lambda i: live["long"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _signals=_NS(update=lambda close: live["crosses"]),
        _enabled_pairs=("ma12", "ma13", "ma23"), _active_pair=pair,
        _entry_order_id=None, _entry_signal_close=None,
        _take_profit_price=None, _stop_loss_price=None, _exit_pending=False,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter_long=lambda pair, close: calls.append(("enter", pair, close)),
    )
    for name in ("_latch_exit", "_rebuild_levels", "_stop_or_target_touched", "_close_position",
                 "_clear_trade_state"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_flat_crossover_enters_long_via_sizing_path():
    stub, calls, _ = _stub(crosses=_UP)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", "ma12", 100.0)]


def test_existing_long_blocks_second_entry():
    stub, calls, _ = _stub(long=True, crosses=_UP, pair="ma13")
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_pair_crossunder_closes_reduce_only():
    stub, calls, _ = _stub(long=True, crosses=_DOWN, pair="ma12")
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)]


def test_stop_latches_reduce_only_close_until_flat():
    stub, calls, live = _stub(long=True, pair="ma12")
    stub._stop_loss_price, stub._take_profit_price = 85.0, 130.0
    _Strategy.on_bar(stub, _mbar(low=85.01))
    assert calls == []
    live["crosses"] = _UP
    _Strategy.on_bar(stub, _mbar(low=85.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    live["crosses"] = _NO
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not [c for c in calls if c[0] == "enter"]


def test_restart_rebuilds_stop_and_target_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=170.5))
    assert calls == [] and stub._stop_loss_price == pytest.approx(170.0)
    assert stub._take_profit_price == pytest.approx(260.0)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=170.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_long_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, crosses=_UP)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_entry_rejected_by_sizing_submits_nothing():
    submitted = []
    stub = _NS(instrument=object(), _qty=lambda price: None, submit_order=submitted.append)
    _Strategy._enter_long(stub, "ma12", 100.0)
    assert submitted == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
