from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.macd_golden_cross_and_death_cross_strategy as package
from strategies.macd_golden_cross_and_death_cross_strategy.strategy import (
    MacdGoldenCrossAndDeathCrossStrategy,
)
from strategies.macd_golden_cross_and_death_cross_strategy.strategy import (
    MacdGoldenCrossAndDeathCrossStrategyConfig,
)
from strategies.macd_golden_cross_and_death_cross_strategy.strategy import _RollingEma


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class MacdGoldenCrossAndDeathCrossStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith(
                "strategies.macd_golden_cross_and_death_cross_strategy",
            )
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith(
                "strategies.macd_golden_cross_and_death_cross_strategy",
            )
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(configs, [MacdGoldenCrossAndDeathCrossStrategyConfig])
        self.assertEqual(strategies, [MacdGoldenCrossAndDeathCrossStrategy])

    def test_discovery_resolves_the_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_golden_cross_and_death_cross_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, MacdGoldenCrossAndDeathCrossStrategy)
        self.assertIs(descriptor.config_cls, MacdGoldenCrossAndDeathCrossStrategyConfig)

    def test_source_defaults_are_explicitly_constructible(self) -> None:
        config = MacdGoldenCrossAndDeathCrossStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            signal_length=9,
            buy_sell_enabled=True,
        )

        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_length, 9)
        self.assertTrue(config.buy_sell_enabled)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads(
            (PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"),
        )
        config = instantiate_config_class(
            MacdGoldenCrossAndDeathCrossStrategyConfig,
            payload["strategy"],
        )

        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(
            config.warmup_days * 24,
            config.slow_length + config.signal_length - 1,
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_signal_direction_matches_strict_source_crossings(self) -> None:
        signal = MacdGoldenCrossAndDeathCrossStrategy._signal_direction

        self.assertEqual(
            signal(
                previous_macd=1.0,
                previous_signal=1.0,
                current_macd=1.1,
                current_signal=1.0,
            ),
            1,
        )
        self.assertEqual(
            signal(
                previous_macd=1.0,
                previous_signal=1.0,
                current_macd=0.9,
                current_signal=1.0,
            ),
            -1,
        )
        self.assertEqual(
            signal(
                previous_macd=1.1,
                previous_signal=1.0,
                current_macd=1.2,
                current_signal=1.0,
            ),
            0,
        )

    def test_position_actions_remain_long_only(self) -> None:
        action = MacdGoldenCrossAndDeathCrossStrategy._action_for_signal

        self.assertEqual(action(1, is_long=False, is_short=False), "enter_long")
        self.assertEqual(action(-1, is_long=True, is_short=False), "exit_long")
        self.assertIsNone(action(-1, is_long=False, is_short=False))
        self.assertIsNone(action(1, is_long=False, is_short=True))
        self.assertIsNone(action(1, is_long=True, is_short=False))

    def test_ema_waits_for_a_complete_seed_window(self) -> None:
        average = _RollingEma(3)

        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertEqual(average.update(3.0), 2.0)
        self.assertEqual(average.update(4.0), 3.0)

    def test_marketplace_keeps_assigned_version(self) -> None:
        marketplace = json.loads(
            (PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"),
        )

        self.assertEqual(marketplace["slug"], "macd-golden-cross-and-death-cross-strategy")

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.macd_golden_cross_and_death_cross_strategy import strategy as _module
from strategies.macd_golden_cross_and_death_cross_strategy.strategy import MacdGoldenCrossAndDeathCrossStrategy as _Strategy
from strategies.macd_golden_cross_and_death_cross_strategy.strategy import MacdGoldenCrossAndDeathCrossStrategyConfig as _Config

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
    assert event["strategy_slug"] == "macd-golden-cross-and-death-cross-strategy"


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
    {'order_fraction': 0.9},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 150.0},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1 * 61.133 / 100000)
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


# --- Behaviour: entries, loss exit latch, restart and reversal --------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"
_LONG = 1
_SHORT = None
_NONE = 0


def _behaviour_stub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    fields = {k: getattr(full, k) for k in full.__struct_fields__}
    fields.update(instrument_id=_INSTRUMENT, bar_type="BT")
    stub = _NS(
        id="S-1", config=_NS(**fields), instrument=_NS(multiplier=1.0), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only=False: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    for key, value in {"_action_for_signal": _Strategy._action_for_signal}.items():
        setattr(stub, key, value)
    stub._enter = lambda side, price, *a, **k: calls.append(("enter", side)) or True
    for name in ['_has_pending', '_latch_exit', '_stop_hit', 'on_bar']:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)


def _run(stub, signals, bar=None):
    stub._update_indicators = lambda c: signals
    stub.on_bar(bar or _vbar())


def _flat(state):
    state.update(long=False, short=False, positions=[])


def test_flat_signal_enters():
    stub, calls, _ = _behaviour_stub()
    _run(stub, _LONG)
    assert calls == [("enter", _Side.BUY)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _behaviour_stub(pending=True)
    _run(stub, _LONG)
    assert not [c for c in calls if c[0] == "enter"]


def test_loss_exit_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _behaviour_stub(long=True, avg=100.0)
    _run(stub, _NONE, _vbar(low=95.01))
    assert calls == []
    _run(stub, _LONG, _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, _LONG)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _LONG)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_position_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _behaviour_stub(long=True, avg=200.0)
    _run(stub, _NONE, _vbar(low=190.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, _NONE, _vbar(low=190.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed_by_latch():
    stub, calls, _ = _behaviour_stub(long=True, record=False)
    _run(stub, _NONE)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_death_cross_exit_latches():
    stub, calls, _ = _behaviour_stub(long=True)
    _run(stub, -1)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
