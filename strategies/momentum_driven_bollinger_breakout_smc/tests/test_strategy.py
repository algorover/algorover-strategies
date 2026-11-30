from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.momentum_driven_bollinger_breakout_smc.strategy import MomentumDrivenBollingerBreakoutSmc
from strategies.momentum_driven_bollinger_breakout_smc.strategy import MomentumDrivenBollingerBreakoutSmcConfig
from strategies.momentum_driven_bollinger_breakout_smc.strategy import _SignalState


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def source_default_config(**overrides) -> MomentumDrivenBollingerBreakoutSmcConfig:
    """Build explicit FMZ defaults without coupling tests to the recommended preset file."""
    values = {
        "instrument_id": InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
        "bar_type": BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        "bb_length": 55,
        "bb_stddev": 2.0,
        "confirm_trend": True,
        "order_block_length": 20,
        "swing_length": 12,
        "momentum_filter": True,
        "momentum_body_percent": 70.0,
        "warmup_days": 55,
    }
    values.update(overrides)
    return MomentumDrivenBollingerBreakoutSmcConfig(**values)


class MomentumDrivenBollingerBreakoutSmcTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "momentum_driven_bollinger_breakout_smc",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, MomentumDrivenBollingerBreakoutSmc)
        self.assertIs(descriptor.config_cls, MomentumDrivenBollingerBreakoutSmcConfig)

    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = source_default_config()

        self.assertEqual(config.bb_length, 55)
        self.assertEqual(config.bb_stddev, 2.0)
        self.assertTrue(config.confirm_trend)
        self.assertEqual(config.order_block_length, 20)
        self.assertEqual(config.swing_length, 12)
        self.assertTrue(config.momentum_filter)
        self.assertEqual(config.momentum_body_percent, 70.0)
        self.assertEqual(config.order_fraction, 0.05)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(MomentumDrivenBollingerBreakoutSmcConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.bb_length)

    def test_long_and_short_signals_preserve_direction(self) -> None:
        long_state = _SignalState(source_default_config(bb_length=6, swing_length=2, order_block_length=2))
        for _ in range(6):
            long_state.update(open_price=9.5, high=10.0, low=9.0, close=9.5)
        long_decision = long_state.update(open_price=9.6, high=13.0, low=9.5, close=12.5)

        short_state = _SignalState(source_default_config(bb_length=6, swing_length=2, order_block_length=2))
        for _ in range(6):
            short_state.update(open_price=10.5, high=11.0, low=10.0, close=10.5)
        short_decision = short_state.update(open_price=10.4, high=10.5, low=7.0, close=7.5)

        self.assertEqual(long_decision.entry_side, OrderSide.BUY)
        self.assertEqual(short_decision.entry_side, OrderSide.SELL)

    def test_momentum_filter_rejects_a_weak_breakout_candle(self) -> None:
        state = _SignalState(source_default_config(bb_length=6, swing_length=2, order_block_length=2))
        for _ in range(6):
            state.update(open_price=9.5, high=10.0, low=9.0, close=9.5)

        decision = state.update(open_price=12.0, high=13.0, low=9.5, close=12.5)

        self.assertIsNone(decision.entry_side)

    def test_marketplace_version_is_not_below_assigned_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        version = tuple(int(part) for part in marketplace["version"].split("."))
        self.assertGreaterEqual(version, (2, 0, 0))

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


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

from strategies.momentum_driven_bollinger_breakout_smc import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumDrivenBollingerBreakoutSmc
_CFG = _module.MomentumDrivenBollingerBreakoutSmcConfig
_SLUG = "momentum-driven-bollinger-breakout-smc"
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
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.05)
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


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _pending_reversal=None, _pending_reversal_price=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def _decision(side=None, exit_long=False, exit_short=False):
    return _module._SignalDecision(entry_side=side, exit_long=exit_long, exit_short=exit_short)


def test_v3_flat_entries_and_signal_exit_reduce_only():
    stub, calls, _ = _stub()
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), _decision(_Side.SELL))
    assert calls == [("enter", _Side.SELL, 100.0)]
    stub, calls, _ = _stub(long=True)
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), _decision(_Side.BUY))
    assert calls == []
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), _decision(exit_long=True))
    assert calls == [("close", _INSTRUMENT, True)]


def test_v3_reversal_does_not_open_while_opposite_side_is_open():
    stub, calls, state = _stub(long=True)
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), _decision(_Side.SELL))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._pending_reversal == _Side.SELL
    event = _NS(instrument_id=_INSTRUMENT)
    _CLS.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"] and stub._pending_reversal is None
    stub._pending_reversal, stub._pending_reversal_price = _Side.SELL, 100.0
    state["positions"], state["pending"] = [], True
    _CLS.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"]
    stub._pending_reversal, stub._pending_reversal_price = _Side.SELL, 100.0
    state["pending"] = False
    _CLS.on_position_closed(stub, event)
    assert calls[-1] == ("enter", _Side.SELL, 100.0)


def test_v3_long_and_short_stop_cancel_close_reduce_only_and_latch():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(long=True)
    _CLS._trade(stub, _market_bar(101.0, 100.0 - pct + 0.01, 100.0), _decision())
    assert calls == [] and stub._exit_pending is False
    _CLS._trade(stub, _market_bar(101.0, 100.0 - pct, 100.0 - pct), _decision(_Side.SELL))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._pending_reversal is None
    stub, calls, _ = _stub(short=True)
    _CLS._trade(stub, _market_bar(100.0 + pct, 99.0, 100.0 + pct), _decision())
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _CLS._trade(stub, _market_bar(201.0, 200.0 * (1 - pct / 100.0), 199.0), _decision())
    assert ("close", _INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _stub(short=True, open_positions=[])
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), _decision())
    assert ("close", _INSTRUMENT, True) in calls and stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), _decision(_Side.BUY))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), _decision(_Side.BUY))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.06},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
