import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_brick_strategy import MomentumBrickStrategy
from strategies.momentum_brick_strategy import MomentumBrickStrategyConfig
from strategies.momentum_brick_strategy.strategy import BrickState
from strategies.momentum_brick_strategy.strategy import WilderAtr
from strategies.momentum_brick_strategy.strategy import advance_brick


class MomentumBrickStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = MomentumBrickStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            atr_period=14,
            margin=True,
            warmup_days=14,
        )
        self.assertEqual(config.atr_period, 14)
        self.assertTrue(config.margin)
        self.assertEqual(config.order_fraction, 1.0)

    def test_wilder_atr_seeds_with_simple_average(self) -> None:
        atr = WilderAtr(3)
        self.assertIsNone(atr.update(high=11.0, low=9.0, close=10.0))
        self.assertIsNone(atr.update(high=13.0, low=10.0, close=12.0))
        self.assertAlmostEqual(
            atr.update(high=14.0, low=11.0, close=13.0),
            8.0 / 3.0,
        )

    def test_brick_crossovers_preserve_direction(self) -> None:
        state, long_signal, short_signal = advance_brick(
            BrickState(),
            close=100.0,
            atr=10.0,
        )
        self.assertEqual(state, BrickState(brick1=10.0, brick2=0.0))
        self.assertTrue(long_signal)
        self.assertFalse(short_signal)

        state, long_signal, short_signal = advance_brick(
            state,
            close=-1.0,
            atr=10.0,
        )
        self.assertEqual(state, BrickState(brick1=0.0, brick2=10.0))
        self.assertFalse(long_signal)
        self.assertTrue(short_signal)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = MomentumBrickStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            atr_period=strategy_data["atr_period"],
            margin=strategy_data["margin"],
            order_fraction=strategy_data["order_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(
            preset["backtest"]["markets"][0]["bar_type"],
            strategy_data["bar_type"],
        )

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "momentum_brick_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, MomentumBrickStrategy)
        self.assertIs(descriptor.config_cls, MomentumBrickStrategyConfig)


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

from strategies.momentum_brick_strategy import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumBrickStrategy
_CFG = _module.MomentumBrickStrategyConfig
_SLUG = "momentum-brick-strategy"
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
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.95)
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
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_reverse"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def test_v3_flat_entries_and_margin_switch():
    stub, calls, _ = _stub()
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), (True, False))
    assert calls == [("enter", _Side.BUY, 100.0)]
    stub, calls, _ = _stub()
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), (False, True))
    assert calls == [("enter", _Side.SELL, 100.0)]
    stub, calls, _ = _stub(margin=False)
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), (False, True))
    assert calls == []
    stub, calls, _ = _stub(long=True, margin=False)
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), (False, True))
    assert calls == [("close", _INSTRUMENT, True)] and stub._deferred_entry is None
    stub, calls, _ = _stub(long=True)
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), (True, False))
    assert calls == []


def test_v3_reversal_does_not_open_while_opposite_side_is_open():
    stub, calls, state = _stub(long=True)
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), (False, True))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.SELL, 100.0)
    event = _NS(instrument_id=_INSTRUMENT)
    state["positions"] = [_NS(avg_px_open=100.0)]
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
    _CLS._trade(stub, _market_bar(101.0, 100.0 - pct + 0.01, 100.0), None)
    assert calls == [] and stub._exit_pending is False
    _CLS._trade(stub, _market_bar(101.0, 100.0 - pct, 100.0 - pct), (False, True))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    stub, calls, _ = _stub(short=True)
    _CLS._trade(stub, _market_bar(100.0 + pct, 99.0, 100.0 + pct), (True, False))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _CLS._trade(stub, _market_bar(201.0, 200.0 * (1 - pct / 100.0), 199.0), None)
    assert ("close", _INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _stub(short=True, open_positions=[])
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), None)
    assert ("close", _INSTRUMENT, True) in calls and stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), (True, False))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), (True, False))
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
