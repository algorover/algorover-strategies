from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ma_single_moving_average_trend.strategy import MaSingleMovingAverageTrend
from strategies.ma_single_moving_average_trend.strategy import MaSingleMovingAverageTrendConfig
from strategies.ma_single_moving_average_trend.strategy import ma_ratio_action
from strategies.ma_single_moving_average_trend.strategy import simple_moving_average


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class MaSingleMovingAverageTrendTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = MaSingleMovingAverageTrendConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            ma_length=120,
            entry_ratio=1.000001,
            exit_ratio=0.999999,
            warmup_days=1,
        )
        strategy = MaSingleMovingAverageTrend(config)
        self.assertEqual(strategy.config.ma_length, 120)
        self.assertEqual(float(strategy.config.entry_ratio), 1.000001)
        self.assertEqual(float(strategy.config.exit_ratio), 0.999999)
        self.assertEqual(float(strategy.config.order_fraction), 1.0)

    def test_simple_moving_average_uses_final_complete_window(self) -> None:
        self.assertEqual(simple_moving_average([1.0, 2.0, 3.0, 4.0], 3), 3.0)
        with self.assertRaises(ValueError):
            simple_moving_average([1.0], 2)

    def test_ma_ratio_action_preserves_long_only_source_direction(self) -> None:
        self.assertEqual(
            ma_ratio_action(
                current_ma=100.0002,
                previous_ma=100.0,
                is_long=False,
                entry_ratio=1.000001,
                exit_ratio=0.999999,
            ),
            "enter_long",
        )
        self.assertEqual(
            ma_ratio_action(
                current_ma=99.9998,
                previous_ma=100.0,
                is_long=True,
                entry_ratio=1.000001,
                exit_ratio=0.999999,
            ),
            "exit_long",
        )
        self.assertIsNone(
            ma_ratio_action(
                current_ma=99.0,
                previous_ma=100.0,
                is_long=False,
                entry_ratio=1.000001,
                exit_ratio=0.999999,
            ),
        )

    def test_invalid_thresholds_and_warmup_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MaSingleMovingAverageTrend(
                MaSingleMovingAverageTrendConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=BAR_TYPE,
                    entry_ratio=1.0,
                ),
            )
        with self.assertRaises(ValueError):
            MaSingleMovingAverageTrend(
                MaSingleMovingAverageTrendConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=BAR_TYPE,
                    ma_length=2000,
                    warmup_days=1,
                ),
            )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_payload = dict(payload["strategy"])
        strategy_payload["instrument_id"] = InstrumentId.from_str(
            strategy_payload["instrument_id"],
        )
        strategy_payload["bar_type"] = BarType.from_str(strategy_payload["bar_type"])
        config = MaSingleMovingAverageTrendConfig(**strategy_payload)
        strategy = MaSingleMovingAverageTrend(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertIsInstance(strategy, MaSingleMovingAverageTrend)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "ma_single_moving_average_trend",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, MaSingleMovingAverageTrend)
        self.assertIs(descriptor.config_cls, MaSingleMovingAverageTrendConfig)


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

from strategies.ma_single_moving_average_trend import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MaSingleMovingAverageTrend
_CFG = _module.MaSingleMovingAverageTrendConfig
_SLUG = "ma-single-moving-average-trend"
_LEGACY_NOTIONAL = 1.0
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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _CLS._qty(stub, 100.0, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0, max_total_exposure_fraction=1.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0, max_total_exposure_fraction=1.0))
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


_BAR_TYPE = _BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR_TYPE, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close), open=_NS(as_double=lambda: close))


def _long_stub(*, long=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def test_v3_entry_only_from_flat_and_never_adds():
    stub, calls, _ = _long_stub()
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), True, False)
    assert calls == [("enter", 100.0)]
    stub2, calls2, _ = _long_stub(long=True)
    _CLS._trade(stub2, _market_bar(101.0, 99.0, 100.0), True, False)
    assert calls2 == []
    stub3, calls3, _ = _long_stub(pending=True)
    _CLS._trade(stub3, _market_bar(101.0, 99.0, 100.0), True, False)
    # Source behaviour: stale working orders are cancelled; no entry on that bar.
    assert calls3 == [("cancel", _INSTRUMENT)]


def test_v3_signal_exit_is_reduce_only():
    stub, calls, _ = _long_stub(long=True)
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), False, True)
    assert calls == [("close", _INSTRUMENT, True)]


def test_v3_long_stop_cancels_and_closes_reduce_only_and_latches():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _long_stub(long=True, avg_px_open=100.0)
    _CLS._trade(stub, _market_bar(101.0, 100.0 - pct + 0.01, 100.0), False, False)
    assert calls == []
    _CLS._trade(stub, _market_bar(101.0, 100.0 - pct, 100.0 - pct), True, False)
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _long_stub(long=True, avg_px_open=200.0)
    _CLS._trade(stub, _market_bar(201.0, 200.0 * (1 - pct / 100.0), 199.0), False, False)
    assert ("close", _INSTRUMENT, True) in calls
    stub2, calls2, _ = _long_stub(long=True, open_positions=[])
    _CLS._trade(stub2, _market_bar(101.0, 99.0, 100.0), False, False)
    assert ("close", _INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _long_stub(pending=True)
    stub._exit_pending = True
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), True, False)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), True, False)
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
