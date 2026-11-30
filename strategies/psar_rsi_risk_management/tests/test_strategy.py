import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
import strategies.psar_rsi_risk_management as strategy_package
from strategies.psar_rsi_risk_management import PsarRsiRiskManagement
from strategies.psar_rsi_risk_management import PsarRsiRiskManagementConfig
from strategies.psar_rsi_risk_management.strategy import _Rsi
from strategies.psar_rsi_risk_management.strategy import _cross_signals


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class StrategyTests(unittest.TestCase):
    def make_config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            "psar_start": 0.02,
            "psar_increment": 0.02,
            "psar_maximum": 0.2,
            "rsi_length": 14,
            "rsi_overbought": 70.0,
            "rsi_oversold": 30.0,
            "take_profit_pct": 5.0,
            "stop_loss_pct": 3.0,
            "initial_capital": 100000.0,
            "order_fraction": 0.1,
            "max_total_exposure_fraction": 0.12,
            "warmup_days": 7,
        }
        values.update(overrides)
        return PsarRsiRiskManagementConfig(**values)

    def test_fmz_defaults_construct_explicitly(self):
        strategy = PsarRsiRiskManagement(self.make_config())

        self.assertEqual(strategy.config.rsi_length, 14)
        self.assertEqual(strategy.config.psar_start, 0.02)
        self.assertEqual(strategy.config.take_profit_pct, 5.0)
        self.assertEqual(strategy.config.stop_loss_pct, 3.0)
        self.assertEqual(strategy.config.order_fraction, 0.1)

    def test_signal_direction_matches_fmz_conditions(self):
        buy, sell = _cross_signals(
            previous_close=99.0,
            close=102.0,
            previous_psar=100.0,
            psar=101.0,
            rsi=29.0,
            overbought=70.0,
            oversold=30.0,
        )
        self.assertTrue(buy)
        self.assertFalse(sell)

        buy, sell = _cross_signals(
            previous_close=102.0,
            close=99.0,
            previous_psar=101.0,
            psar=100.0,
            rsi=71.0,
            overbought=70.0,
            oversold=30.0,
        )
        self.assertFalse(buy)
        self.assertTrue(sell)

    def test_thresholds_are_strict(self):
        buy, _ = _cross_signals(
            previous_close=99.0,
            close=102.0,
            previous_psar=100.0,
            psar=101.0,
            rsi=30.0,
            overbought=70.0,
            oversold=30.0,
        )
        self.assertFalse(buy)

    def test_rsi_uses_wilder_seed_and_smoothing(self):
        rsi = _Rsi(3)
        for close in (10.0, 11.0, 12.0, 11.0):
            rsi.update(close)
        self.assertTrue(rsi.initialized)
        self.assertAlmostEqual(rsi.value, 66.6666666667)

        rsi.update(12.0)
        self.assertAlmostEqual(rsi.value, 77.7777777778)

    def test_brackets_match_fmz_percentages(self):
        strategy = PsarRsiRiskManagement(self.make_config())
        strategy._set_brackets(100.0)

        self.assertEqual(strategy._take_profit_price, 105.0)
        self.assertEqual(strategy._stop_price, 97.0)
        self.assertTrue(strategy._bracket_hit(high=105.0, low=100.0))
        self.assertTrue(strategy._bracket_hit(high=100.0, low=97.0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"]
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])

        config = PsarRsiRiskManagementConfig(**strategy_values)
        PsarRsiRiskManagement(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)

    def test_local_discovery_resolves_package(self):
        resolved = resolve_strategy("psar_rsi_risk_management")
        self.assertIsNotNone(resolved)

    def test_package_exports_one_config_and_one_strategy(self):
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [PsarRsiRiskManagementConfig])
        self.assertEqual(strategies, [PsarRsiRiskManagement])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.psar_rsi_risk_management import strategy as _module
from strategies.psar_rsi_risk_management.strategy import PsarRsiRiskManagement as _Strategy
from strategies.psar_rsi_risk_management.strategy import PsarRsiRiskManagementConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "psar-rsi-risk-management"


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
        result = _Strategy._quantity(stub, 100.0)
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
    assert event["strategy_slug"] == _SLUG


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
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"order_fraction": 0.2},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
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
    # Source sizing mapping: notional_fraction 0.1 at leverage 1.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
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


# --- exits, latch, reversal and restart ---------------------------------------------

_INSTRUMENT = "X.BINANCE"


def _gstub(*, long=False, short=False, avg=100.0, record=True, pending=False, **attrs):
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
    for key, value in attrs.items():
        setattr(stub, key, value)
    stub._quantity = lambda price: calls.append(("enter",)) or 1.0
    stub.submit_order = lambda order: calls.append(("submit", order.side))
    stub.order_factory = _NS(market=lambda instrument_id, order_side, quantity: _NS(side=order_side))
    for name, member in vars(_Strategy).items():
        if callable(member) and not name.startswith("__") and name not in (
            "_quantity", "on_start", "on_stop", "on_reset",
        ):
            setattr(stub, name, _MethodType(member, stub))
    return stub, calls, state


def _entries(calls):
    return [c[1] for c in calls if c[0] == "submit"]


def _vbar(high=100.5, low=99.5, close=100.0, open_=100.0, ts=0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts, ts_init=ts)


def _gstub(_base=_gstub, **kw):
    stub, calls, state = _base(**kw)
    stub._stop_price = 0.0
    stub._take_profit_price = 0.0
    return stub, calls, state


def test_entry_sets_signal_close_bracket():
    stub, calls, _ = _gstub()
    _run(stub, 1, _vbar(close=100.0))
    assert _entries(calls) == [_Side.BUY]
    cfg = _v3_config()
    assert stub._stop_price == pytest.approx(100.0 * (1 - cfg.stop_loss_pct / 100))
    assert stub._take_profit_price == pytest.approx(100.0 * (1 + cfg.take_profit_pct / 100))


def _run(stub, direction, bar=None):
    stub._advance = lambda b, **kw: (direction == 1, direction == -1)
    stub.on_bar(bar or _vbar())


def _stop_low(avg=100.0):
    return avg * (100.0 - _v3_config().stop_loss_pct) / 100.0


def test_flat_signal_enters():
    stub, calls, _ = _gstub()
    _run(stub, 1)
    assert _entries(calls) == [_Side.BUY]


def test_pending_order_blocks_entry():
    stub, calls, _ = _gstub(pending=True)
    _run(stub, 1)
    assert not _entries(calls)


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _gstub(long=True, avg=100.0)
    _run(stub, 0, _vbar(low=_stop_low() + 0.01))
    assert calls == []
    _run(stub, 1, _vbar(low=_stop_low()))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    _run(stub, 1)
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and _entries(calls) == [_Side.BUY]


def test_exit_signal_closes_reduce_only():
    stub, calls, _ = _gstub(long=True)
    _run(stub, -1)
    assert calls == [("close", True)]


def test_long_only_never_sells_to_open():
    stub, calls, _ = _gstub()
    _run(stub, -1)
    assert calls == []


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _gstub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _gstub(long=True, avg=200.0)
    _run(stub, 0, _vbar(low=_stop_low(200.0) + 0.5, high=200.5, close=200.0, open_=200.0))
    assert calls == []
    _run(stub, 0, _vbar(low=_stop_low(200.0), high=200.5, close=200.0, open_=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _gstub(long=True)
    _run(stub, 1)
    assert calls == []

if __name__ == "__main__":
    unittest.main()
