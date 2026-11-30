import importlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.rsi_and_moving_average_combination_mt5_martingale_scalping_strategy import (
    RsiMovingAverageCombinationMartingaleScalping,
    RsiMovingAverageCombinationMartingaleScalpingConfig,
)
from strategies.rsi_and_moving_average_combination_mt5_martingale_scalping_strategy.strategy import (
    _signal_state,
)


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


PACKAGE_DIR = Path(__file__).resolve().parents[1]
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_and_signal_direction(self) -> None:
        config = RsiMovingAverageCombinationMartingaleScalpingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(config.rsi_overbought, 70)
        self.assertEqual(config.rsi_oversold, 30)
        self.assertEqual(config.oscillator_period, 5)
        self.assertEqual(config.k1, 0.2)
        self.assertEqual(config.k2, 0.5)
        self.assertEqual(config.trend_activity, 1.0)
        self.assertEqual(config.decrease_per_order, 0.1)
        self.assertEqual(
            _signal_state(
                oscillator=49.0,
                rsi=29.0,
                rsi_overbought=config.rsi_overbought,
                rsi_oversold=config.rsi_oversold,
                k1=config.k1,
                k2=config.k2,
                trend_activity=config.trend_activity,
            ),
            (True, False),
        )
        self.assertEqual(
            _signal_state(
                oscillator=81.0,
                rsi=71.0,
                rsi_overbought=config.rsi_overbought,
                rsi_oversold=config.rsi_oversold,
                k1=config.k1,
                k2=config.k2,
                trend_activity=config.trend_activity,
            ),
            (False, True),
        )

    def test_source_uses_strict_thresholds_and_active_trend(self) -> None:
        common = {
            "rsi_overbought": 70,
            "rsi_oversold": 30,
            "k1": 0.2,
            "k2": 0.5,
        }
        self.assertEqual(_signal_state(oscillator=50.0, rsi=29.0, trend_activity=1.0, **common), (False, False))
        self.assertEqual(_signal_state(oscillator=49.0, rsi=30.0, trend_activity=1.0, **common), (False, False))
        self.assertEqual(_signal_state(oscillator=49.0, rsi=29.0, trend_activity=0.0, **common), (False, False))
        self.assertEqual(_signal_state(oscillator=80.0, rsi=71.0, trend_activity=1.0, **common), (False, False))
        self.assertEqual(_signal_state(oscillator=81.0, rsi=70.0, trend_activity=1.0, **common), (False, False))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        preset = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = RsiMovingAverageCombinationMartingaleScalpingConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            rsi_overbought=strategy_data["rsi_overbought"],
            rsi_oversold=strategy_data["rsi_oversold"],
            oscillator_period=strategy_data["oscillator_period"],
            k1=strategy_data["k1"],
            k2=strategy_data["k2"],
            trend_activity=strategy_data["trend_activity"],
            decrease_per_order=strategy_data["decrease_per_order"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(
            preset["backtest"]["markets"][0]["bar_type"],
            strategy_data["bar_type"],
        )

    def test_package_exports_and_discovery(self) -> None:
        resolved = resolve_strategy("rsi_and_moving_average_combination_mt5_martingale_scalping_strategy")
        self.assertIs(resolved.strategy_cls, RsiMovingAverageCombinationMartingaleScalping)
        self.assertIs(resolved.config_cls, RsiMovingAverageCombinationMartingaleScalpingConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.rsi_and_moving_average_combination_mt5_martingale_scalping_strategy import strategy as _module
from strategies.rsi_and_moving_average_combination_mt5_martingale_scalping_strategy.strategy import RsiMovingAverageCombinationMartingaleScalping as _Strategy
from strategies.rsi_and_moving_average_combination_mt5_martingale_scalping_strategy.strategy import RsiMovingAverageCombinationMartingaleScalpingConfig as _Config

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
    assert event["strategy_slug"] == "rsi-moving-average-combination-mt5-martingale-scalping-strategy"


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
    {'order_fraction': 0.05},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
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
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- V3 order-path behaviour --------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, bind=(), **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: 1.0))]
             if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT, "bar_type": "BT"})
    stub = _NS(
        id="S-1", config=cfg, instrument=_NS(multiplier=1.0), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"],
                      is_flat=lambda i: not (state["long"] or state["short"])),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None, **attrs,
    )
    stub._enter = lambda side, price=None, *a: calls.append(("enter", side)) or True
    for name in bind:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0, ts=10):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts)


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


_BIND = ("on_bar", "_latch_exit", "_average_entry", "_risk_exit_hit", "_has_pending")


def _run(stub, long=False, short=False, bar=None):
    stub._advance = lambda b, trade: (long, short)
    stub.on_bar(bar or _vbar())


def test_flat_long_condition_enters_and_long_does_not_add():
    stub, calls, _ = _stub(bind=_BIND)
    _run(stub, long=True)
    assert calls == [("enter", _Side.BUY)]
    stub, calls, _ = _stub(long=True, bind=_BIND)
    _run(stub, long=True)
    assert calls == []


def test_condition_exit_closes_without_same_bar_reversal():
    stub, calls, _ = _stub(long=True, bind=_BIND)
    _run(stub, short=True)
    assert calls == [("close", True)] and not stub._exit_pending


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _stub(long=True, avg=100.0, bind=_BIND)
    _run(stub, long=True, bar=_vbar(low=90.01))
    assert calls == []
    _run(stub, long=True, bar=_vbar(low=90.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, long=True)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, long=True)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False, bind=_BIND)
    _run(stub, long=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_uses_avg_px_open_stop():
    stub, calls, _ = _stub(long=True, avg=200.0, bind=_BIND)
    _run(stub, long=True, bar=_vbar(high=201.0, low=180.5, close=195.0))
    assert calls == []
    _run(stub, long=True, bar=_vbar(high=201.0, low=180.0, close=195.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, bind=_BIND)
    _run(stub, long=True)
    assert calls == []


def test_order_fraction_maps_fixed_one_eth_at_median_close():
    cfg = _v3_preset()["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(1860.175, rel=1e-6)


class MarketplaceInstallContractTest(unittest.TestCase):
    def test_loads_when_installed_under_marketplace_slug(self) -> None:
        installed_name = "rsi_moving_average_combination_mt5_martingale_scalping_strategy"
        class_name = "RsiMovingAverageCombinationMartingaleScalping"
        source = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "strategies"
            shutil.copytree(
                source,
                root / installed_name,
                ignore=shutil.ignore_patterns("tests", "__pycache__", "*.pyc", ".descriptor"),
            )
            (root / "__init__.py").write_text("", encoding="utf-8")
            saved = {
                key: sys.modules.pop(key)
                for key in list(sys.modules)
                if key == "strategies" or key.startswith("strategies.")
            }
            sys.path.insert(0, str(root.parent))
            try:
                importlib.invalidate_caches()
                module = importlib.import_module(f"strategies.{installed_name}")
                strategy = getattr(module, class_name)
                self.assertEqual(strategy.__name__, class_name)
                self.assertEqual(strategy.__module__, f"strategies.{installed_name}.strategy")
            finally:
                sys.path.remove(str(root.parent))
                for key in list(sys.modules):
                    if key == "strategies" or key.startswith("strategies."):
                        del sys.modules[key]
                sys.modules.update(saved)
                importlib.invalidate_caches()
