import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.noros_fast_scalping_rsi_switching_strategy_v17 import NorosFastScalpingRsiSwitchingStrategyV17
from strategies.noros_fast_scalping_rsi_switching_strategy_v17 import NorosFastScalpingRsiSwitchingStrategyV17Config
from strategies.noros_fast_scalping_rsi_switching_strategy_v17.strategy import _all_active
from strategies.noros_fast_scalping_rsi_switching_strategy_v17.strategy import source_signals


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class NorosFastScalpingRsiSwitchingStrategyV17Test(unittest.TestCase):
    def make_signal(self, **overrides) -> tuple[bool, bool, bool]:
        """Build one source decision with explicit, deterministic history."""
        values = {
            "open_price": 100.0,
            "close_price": 90.0,
            "rsi_value": 20.0,
            "body_history": [10.0] * 10,
            "direction_history": [1, -1],
            "rsi_up_history": [0],
            "rsi_down_history": [1],
            "min_history": [0],
            "max_history": [0],
            "close_history": [100.0] * 19 + [90.0],
            "position_quantity": 0.0,
            "position_average_price": 0.0,
            "use_fast_rsi": True,
            "use_min_max": True,
            "use_bar_color": True,
            "use_sma_filter": False,
            "sma_period": 20,
            "rsi_limit": 30.0,
            "rsi_bars": 1,
            "min_max_bars": 1,
        }
        values.update(overrides)
        return source_signals(**values)

    def test_package_exports_one_strategy_pair_and_discovers(self) -> None:
        package = __import__(
            "strategies.noros_fast_scalping_rsi_switching_strategy_v17",
            fromlist=["__all__"],
        )
        self.assertEqual(
            package.__all__,
            [
                "NorosFastScalpingRsiSwitchingStrategyV17",
                "NorosFastScalpingRsiSwitchingStrategyV17Config",
            ],
        )
        self.assertTrue(issubclass(NorosFastScalpingRsiSwitchingStrategyV17Config, StrategyConfig))
        self.assertTrue(issubclass(NorosFastScalpingRsiSwitchingStrategyV17, Strategy))
        descriptor = resolve_strategy("noros_fast_scalping_rsi_switching_strategy_v17")
        self.assertIs(descriptor.strategy_cls, NorosFastScalpingRsiSwitchingStrategyV17)
        self.assertIs(descriptor.config_cls, NorosFastScalpingRsiSwitchingStrategyV17Config)

    def test_explicit_fmz_defaults_construct(self) -> None:
        config = NorosFastScalpingRsiSwitchingStrategyV17Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            enable_long=True,
            enable_short=True,
            use_fast_rsi=True,
            use_min_max=True,
            use_bar_color=True,
            use_sma_filter=False,
            sma_period=20,
            fast_rsi_period=7,
            rsi_limit=30.0,
            rsi_bars=1,
            min_max_bars=1,
        )
        self.assertIsInstance(NorosFastScalpingRsiSwitchingStrategyV17(config), Strategy)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads((package_path / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = NorosFastScalpingRsiSwitchingStrategyV17Config(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        required_bars = max(10, config.sma_period, config.fast_rsi_period)
        self.assertGreaterEqual(config.warmup_days * 24 * 4, required_bars)

    def test_fast_rsi_signals_preserve_direction_and_strict_thresholds(self) -> None:
        self.assertEqual(self.make_signal(), (True, False, False))
        self.assertEqual(
            self.make_signal(rsi_value=30.0, rsi_down_history=[0]),
            (False, False, False),
        )
        self.assertEqual(
            self.make_signal(position_quantity=1.0, position_average_price=85.0),
            (False, False, False),
        )
        self.assertEqual(
            self.make_signal(
                open_price=90.0,
                close_price=100.0,
                rsi_value=80.0,
                rsi_up_history=[1],
                rsi_down_history=[0],
            ),
            (False, True, False),
        )

    def test_min_max_bar_color_and_exit_logic_match_source(self) -> None:
        self.assertEqual(
            self.make_signal(use_fast_rsi=False, min_history=[1], rsi_value=69.0),
            (True, False, False),
        )
        self.assertEqual(
            self.make_signal(
                open_price=90.0,
                close_price=100.0,
                rsi_value=40.0,
                use_fast_rsi=False,
                use_min_max=False,
                direction_history=[1, 1],
            ),
            (False, True, False),
        )
        self.assertEqual(
            self.make_signal(
                open_price=90.0,
                close_price=100.0,
                rsi_value=31.0,
                position_quantity=1.0,
                position_average_price=95.0,
                use_fast_rsi=False,
                use_min_max=False,
                use_bar_color=False,
            ),
            (False, False, True),
        )
        self.assertTrue(_all_active([1, 1], 2))
        self.assertFalse(_all_active([0, 1], 2))

    def test_assigned_marketplace_version_is_preserved(self) -> None:
        package_path = Path(__file__).parents[1]
        marketplace = json.loads((package_path / "marketplace.json").read_text(encoding="utf-8"))
        self.assertTrue(marketplace["version"])  # the batch orchestrator bumps versions


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.noros_fast_scalping_rsi_switching_strategy_v17 import strategy as _module
from strategies.noros_fast_scalping_rsi_switching_strategy_v17.strategy import NorosFastScalpingRsiSwitchingStrategyV17 as _Strategy
from strategies.noros_fast_scalping_rsi_switching_strategy_v17.strategy import NorosFastScalpingRsiSwitchingStrategyV17Config as _Config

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
        result = _Strategy._entry_quantity(stub, 100.0)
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
    assert event["strategy_slug"] == "noros-fast-scalping-rsi-switching-strategy-v17"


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
    {'max_total_exposure_fraction': 1.5},
    {'order_fraction': 1.2},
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
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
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


# --- exits, latch and reversal (flip helpers) ---------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _flip_stub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    stub._enter = lambda side, price, *a: calls.append(("enter", side))
    for name in ("_risk_exit_hit", "_flip", "on_position_closed", "_latch_exit", "_is_flat",
                 "_has_pending", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)


def _run(stub, direction, bar=None):
    stub._target = _MethodType(_Strategy._target, stub)
    stub._update_indicators = lambda bar: None
    stub.config.bar_type = "BT"
    stub.rsi = _NS(initialized=True)
    stub._bodies = [1.0] * 10
    stub._closes = [100.0]
    stub._signals = lambda is_long, is_short: {1: (True, False, False), -1: (False, True, False),
                                               0: (False, False, False)}[direction]
    stub.on_bar(bar or _vbar())


def test_flat_signal_enters():
    stub, calls, _ = _flip_stub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _flip_stub(short=True)
    _run(stub, 1)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.BUY)


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _flip_stub(long=True, avg=100.0)
    _run(stub, 0, _vbar(low=95.01))
    assert calls == []
    _run(stub, 1, _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss():
    stub, calls, _ = _flip_stub(short=True, avg=100.0)
    _run(stub, 0, _vbar(high=105.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _flip_stub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _flip_stub(long=True, avg=200.0)
    _run(stub, 0, _vbar(low=190.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, 0, _vbar(low=190.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _flip_stub(pending=True)
    _run(stub, 1)
    assert calls == []



def test_on_bar_binds_target_for_flip_and_rsi_exit():
    stub, calls, state = _flip_stub(long=True)
    stub._target = _MethodType(_Strategy._target, stub)
    stub._update_indicators = lambda bar: None
    stub.config.bar_type = "BT"
    stub.rsi = _NS(initialized=True)
    stub._bodies = [1.0] * 10
    stub._closes = [100.0]
    stub._signals = lambda is_long, is_short: (False, False, True)
    stub.on_bar(_vbar())
    assert calls == [("close", True)] and stub._deferred_entry is None


def test_short_signal_wins_tie_and_same_side_is_ignored():
    stub, calls, _ = _flip_stub(short=True)
    stub._target = _MethodType(_Strategy._target, stub)
    stub._update_indicators = lambda bar: None
    stub.config.bar_type = "BT"
    stub.rsi = _NS(initialized=True)
    stub._bodies = [1.0] * 10
    stub._closes = [100.0]
    stub._signals = lambda is_long, is_short: (True, True, False)
    stub.on_bar(_vbar())
    assert calls == []
