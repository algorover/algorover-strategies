from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.moving_average_bollinger_breakout as package
from strategies.moving_average_bollinger_breakout.strategy import MovingAverageBollingerBreakoutStrategy
from strategies.moving_average_bollinger_breakout.strategy import MovingAverageBollingerBreakoutStrategyConfig


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class MovingAverageBollingerBreakoutStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.moving_average_bollinger_breakout")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.moving_average_bollinger_breakout")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [MovingAverageBollingerBreakoutStrategyConfig])
        self.assertEqual(concrete_strategies, [MovingAverageBollingerBreakoutStrategy])

    def test_source_defaults_are_represented_by_explicit_config(self) -> None:
        config = MovingAverageBollingerBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(
            (
                config.rsi_length,
                config.oversold,
                config.overbought,
                config.bollinger_length,
                config.bollinger_multiplier,
                config.direction,
                config.macd_fast_length,
                config.macd_slow_length,
                config.macd_signal_length,
                config.consecutive_bars_up,
                config.consecutive_bars_down,
                config.channel_length,
            ),
            (14, 30.0, 70.0, 20, 2.0, 0, 12, 26, 9, 3, 3, 5),
        )

    def test_recommended_preset_is_discoverable_and_consistent(self) -> None:
        descriptor = resolve_strategy("moving_average_bollinger_breakout")
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(MovingAverageBollingerBreakoutStrategyConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertIs(descriptor.strategy_cls, MovingAverageBollingerBreakoutStrategy)
        self.assertIs(descriptor.config_cls, MovingAverageBollingerBreakoutStrategyConfig)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertIn(str(config.instrument_id), str(config.bar_type))
        self.assertGreaterEqual(config.warmup_days * 6, config.macd_slow_length + config.macd_signal_length)

    def test_rsi_and_bollinger_crossings_keep_source_directions(self) -> None:
        directions = MovingAverageBollingerBreakoutStrategy._close_signal_directions(
            previous_rsi=29.0,
            current_rsi=31.0,
            oversold=30.0,
            overbought=70.0,
            previous_close=80.0,
            current_close=82.0,
            previous_lower=81.0,
            current_lower=81.0,
            previous_upper=120.0,
            current_upper=120.0,
        )
        self.assertEqual(directions, [1, 1])

        short_directions = MovingAverageBollingerBreakoutStrategy._close_signal_directions(
            previous_rsi=71.0,
            current_rsi=69.0,
            oversold=30.0,
            overbought=70.0,
            previous_close=121.0,
            current_close=119.0,
            previous_lower=80.0,
            current_lower=80.0,
            previous_upper=120.0,
            current_upper=120.0,
        )
        self.assertEqual(short_directions, [-1, -1])

    def test_channel_breakout_uses_persistent_levels_and_intrabar_path(self) -> None:
        signal = MovingAverageBollingerBreakoutStrategy._channel_breakout_direction(
            open_price=100.0,
            high=111.0,
            low=89.0,
            long_stop=110.0,
            short_stop=90.0,
        )
        self.assertEqual(signal, 1)
        self.assertEqual(
            MovingAverageBollingerBreakoutStrategy._channel_breakout_direction(
                open_price=109.0,
                high=111.0,
                low=89.0,
                long_stop=110.0,
                short_stop=90.0,
            ),
            -1,
        )

    def test_indicator_helpers_match_known_values(self) -> None:
        self.assertEqual(MovingAverageBollingerBreakoutStrategy._wilder_rsi(tuple(range(1, 16)), 14), 100.0)
        lower, upper = MovingAverageBollingerBreakoutStrategy._bollinger_bounds((1.0, 2.0, 3.0), 3, 2.0)
        self.assertAlmostEqual(lower, 0.3670068381)
        self.assertAlmostEqual(upper, 3.6329931619)

    def test_marketplace_keeps_assigned_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.moving_average_bollinger_breakout import strategy as _module
from strategies.moving_average_bollinger_breakout.strategy import MovingAverageBollingerBreakoutStrategy as _Strategy
from strategies.moving_average_bollinger_breakout.strategy import MovingAverageBollingerBreakoutStrategyConfig as _Config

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
    assert event["strategy_slug"] == "moving-average-bollinger-breakout"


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
    stub.config.bar_type = "BT"
    stub._update_state = lambda b, allow_entry: None if direction == 0 else direction
    stub._apply_direction = _MethodType(_Strategy._apply_direction, stub)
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
    _run(stub, 0, _vbar(low=90.01))
    assert calls == []
    _run(stub, 1, _vbar(low=90.0))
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
    _run(stub, 0, _vbar(high=110.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _flip_stub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _flip_stub(long=True, avg=200.0)
    _run(stub, 0, _vbar(low=180.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, 0, _vbar(low=180.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _flip_stub(pending=True)
    _run(stub, 1)
    assert calls == []



def test_restricted_direction_only_closes_opposite_position():
    stub, calls, _ = _flip_stub(short=True)
    stub.config.direction = -1
    _run(stub, 1)
    assert calls == [("close", True)] and stub._deferred_entry is None


def test_order_fraction_maps_fixed_quantity_at_median_price():
    cfg = _v3_preset()["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(1860.175)
