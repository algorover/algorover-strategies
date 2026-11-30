import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_crossover_strategy_based_on_exponential_moving_average import (
    MomentumCrossoverEmaConfig,
)
from strategies.momentum_crossover_strategy_based_on_exponential_moving_average import (
    MomentumCrossoverEmaStrategy,
)
from strategies.momentum_crossover_strategy_based_on_exponential_moving_average.strategy import (
    PierceMASignalState,
)


class MomentumCrossoverEmaTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = MomentumCrossoverEmaConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            length_0=2,
            length_1=10,
            length_2=20,
            length_3=50,
            warmup_days=1,
        )
        strategy = MomentumCrossoverEmaStrategy(config)
        self.assertEqual(
            (
                strategy.config.length_0,
                strategy.config.length_1,
                strategy.config.length_2,
                strategy.config.length_3,
            ),
            (2, 10, 20, 50),
        )

    def test_long_signal_preserves_cross_direction_and_filter(self):
        state = PierceMASignalState(
            previous_ema_1=9.0,
            previous_ema_2=10.0,
            since_descent=2,
            since_start_up=2,
            since_start_down=0,
            since_max_descent=4,
        )
        self.assertEqual(state.update(11.0, 10.0), 1)

    def test_short_signal_preserves_cross_direction_and_filter(self):
        state = PierceMASignalState(
            previous_ema_1=11.0,
            previous_ema_2=10.0,
            since_descent=2,
            since_start_up=0,
            since_start_down=2,
            since_max_ascent=4,
        )
        self.assertEqual(state.update(9.0, 10.0), -1)

    def test_signal_requires_more_than_three_bars_since_extreme(self):
        state = PierceMASignalState(
            previous_ema_1=9.0,
            previous_ema_2=10.0,
            since_descent=2,
            since_start_up=2,
            since_start_down=0,
            since_max_descent=3,
        )
        self.assertEqual(state.update(11.0, 10.0), 1)

        blocked_state = PierceMASignalState(
            previous_ema_1=9.0,
            previous_ema_2=10.0,
            since_descent=2,
            since_start_up=2,
            since_start_down=0,
            since_max_descent=2,
        )
        self.assertEqual(blocked_state.update(11.0, 10.0), 0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_config = preset["strategy"]
        config = MomentumCrossoverEmaConfig(
            instrument_id=InstrumentId.from_str(strategy_config["instrument_id"]),
            bar_type=BarType.from_str(strategy_config["bar_type"]),
            length_0=strategy_config["length_0"],
            length_1=strategy_config["length_1"],
            length_2=strategy_config["length_2"],
            length_3=strategy_config["length_3"],
            order_fraction=strategy_config["order_fraction"],
            max_total_exposure_fraction=strategy_config["max_total_exposure_fraction"],
            initial_capital=strategy_config["initial_capital"],
            warmup_days=strategy_config["warmup_days"],
        )
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        self.assertEqual(preset["backtest"]["markets"][0]["instrument_id"], str(config.instrument_id))
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_package_exports_exact_strategy_types(self):
        import strategies.momentum_crossover_strategy_based_on_exponential_moving_average as package

        self.assertEqual(
            package.__all__,
            ["MomentumCrossoverEmaConfig", "MomentumCrossoverEmaStrategy"],
        )

    def test_local_discovery_resolves_package(self):
        resolved = resolve_strategy(
            "momentum_crossover_strategy_based_on_exponential_moving_average",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(resolved)


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.momentum_crossover_strategy_based_on_exponential_moving_average import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumCrossoverEmaStrategy
_CFG = _module.MomentumCrossoverEmaConfig
_SLUG = "momentum-crossover-strategy-based-on-exponential-moving-average"
_INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _CLS._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0, max_total_exposure_fraction=1.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0, max_total_exposure_fraction=1.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.0075065)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _price(value):
    return _NS(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return _NS(high=_price(high), low=_price(low), close=_price(close),
               open=_price(close if open_ is None else open_))


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None, **cfg):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, **cfg}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_reverse"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def _trade(stub, bar, signal):
    _CLS._trade(stub, bar, *TRADE_ARGS[signal])


def test_v3_flat_entries_and_no_add_to_same_side():
    stub, calls, _ = _stub()
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "long")
    assert calls == [("enter", _Side.BUY, 100.0)]
    stub, calls, _ = _stub()
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "short")
    assert calls == [("enter", _Side.SELL, 100.0)]
    stub, calls, _ = _stub(long=True)
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "long")
    assert calls == []
    stub, calls, _ = _stub(pending=True)
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "long")
    assert calls == []


def test_v3_reversal_does_not_open_while_opposite_side_is_open():
    stub, calls, state = _stub(long=True)
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "short")
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.SELL, 100.0)
    event = _NS(instrument_id=_INSTRUMENT)
    _CLS.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"] and stub._deferred_entry is None
    stub._deferred_entry = (_Side.SELL, 100.0)
    state["positions"], state["pending"] = [], True
    _CLS.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.SELL, 100.0)
    state["pending"] = False
    _CLS.on_position_closed(stub, event)
    assert calls[-1] == ("enter", _Side.SELL, 100.0)


def test_v3_long_and_short_stop_cancel_close_reduce_only_and_latch():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(long=True)
    _trade(stub, _market_bar(101.0, 100.0 - pct + 0.01, 100.0), "none")
    assert calls == [] and stub._exit_pending is False
    _trade(stub, _market_bar(101.0, 100.0 - pct, 100.0 - pct), "short")
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    stub, calls, _ = _stub(short=True)
    _trade(stub, _market_bar(100.0 + pct, 99.0, 100.0 + pct), "long")
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _trade(stub, _market_bar(201.0, 200.0 * (1 - pct / 100.0), 199.0), "none")
    assert ("close", _INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _stub(short=True, open_positions=[])
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "none")
    assert ("close", _INSTRUMENT, True) in calls and stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "long")
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "long")
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


TRADE_ARGS = {"long": (1,), "short": (-1,), "none": (0,)}
