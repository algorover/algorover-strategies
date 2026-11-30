from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.four_hour_stochastic_ema_trend.strategy import FourHourStochasticEmaTrend
from strategies.four_hour_stochastic_ema_trend.strategy import FourHourStochasticEmaTrendConfig
from strategies.four_hour_stochastic_ema_trend.strategy import crossunder
from strategies.four_hour_stochastic_ema_trend.strategy import crossover
from strategies.four_hour_stochastic_ema_trend.strategy import next_ema
from strategies.four_hour_stochastic_ema_trend.strategy import signal_action
from strategies.four_hour_stochastic_ema_trend.strategy import stochastic_value


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


class FourHourStochasticEmaTrendTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = FourHourStochasticEmaTrendConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            ema_fast_period=5,
            ema_medium_period=15,
            ema_slow_period=50,
            stochastic_k_period=13,
            stochastic_d_period=15,
            stochastic_smooth_period=5,
            warmup_days=9,
        )
        strategy = FourHourStochasticEmaTrend(config)
        self.assertEqual(strategy.config.ema_fast_period, 5)
        self.assertEqual(strategy.config.stochastic_d_period, 15)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = FourHourStochasticEmaTrendConfig(**values)
        strategy = FourHourStochasticEmaTrend(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(strategy.config.bar_type.spec.timedelta.total_seconds(), 4 * 60 * 60)

    def test_discovery_resolves_exact_classes(self) -> None:
        resolved = resolve_strategy(
            "four_hour_stochastic_ema_trend", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, FourHourStochasticEmaTrend)
        self.assertIs(resolved.config_cls, FourHourStochasticEmaTrendConfig)

    def test_ema_uses_first_value_seed(self) -> None:
        self.assertEqual(next_ema(None, 100.0, 5), 100.0)
        self.assertAlmostEqual(next_ema(100.0, 106.0, 5), 102.0)
        with self.assertRaises(ValueError):
            next_ema(None, 100.0, 0)

    def test_stochastic_uses_close_and_window_extremes(self) -> None:
        self.assertEqual(stochastic_value(18.0, (10.0, 20.0), (5.0, 8.0)), 86.66666666666667)
        self.assertIsNone(stochastic_value(10.0, (10.0, 10.0), (10.0, 10.0)))

    def test_cross_helpers_match_pine_semantics(self) -> None:
        self.assertTrue(crossover(2.0, 1.0, 1.0, 1.0))
        self.assertFalse(crossover(2.0, 1.0, 2.0, 1.0))
        self.assertTrue(crossunder(1.0, 2.0, 1.0, 1.0))
        self.assertFalse(crossunder(1.0, 2.0, 1.0, 2.0))

    def test_buy_requires_all_three_crossovers_on_same_bar(self) -> None:
        values = {
            "current_k": 55.0,
            "current_d": 50.0,
            "previous_k": 45.0,
            "previous_d": 50.0,
            "current_fast": 101.0,
            "current_medium": 102.0,
            "current_slow": 100.0,
            "previous_fast": 99.0,
            "previous_medium": 100.0,
            "previous_slow": 100.0,
        }
        self.assertEqual(signal_action(**values), "enter_long")
        values["previous_medium"] = 101.0
        self.assertIsNone(signal_action(**values))

    def test_sell_requires_all_three_crossunders_on_same_bar(self) -> None:
        values = {
            "current_k": 45.0,
            "current_d": 50.0,
            "previous_k": 55.0,
            "previous_d": 50.0,
            "current_fast": 99.0,
            "current_medium": 98.0,
            "current_slow": 100.0,
            "previous_fast": 101.0,
            "previous_medium": 100.0,
            "previous_slow": 100.0,
        }
        self.assertEqual(signal_action(**values), "exit_long")
        values["previous_fast"] = 99.0
        self.assertIsNone(signal_action(**values))

    def test_warmup_must_cover_slowest_indicator(self) -> None:
        with self.assertRaises(ValueError):
            FourHourStochasticEmaTrend(
                FourHourStochasticEmaTrendConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=BAR_TYPE,
                    warmup_days=8,
                ),
            )

    def test_ema_periods_must_be_ordered(self) -> None:
        with self.assertRaises(ValueError):
            FourHourStochasticEmaTrend(
                FourHourStochasticEmaTrendConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=BAR_TYPE,
                    ema_fast_period=15,
                    ema_medium_period=5,
                ),
            )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.four_hour_stochastic_ema_trend import strategy as strategy_module
from strategies.four_hour_stochastic_ema_trend import FourHourStochasticEmaTrend as _Strategy, FourHourStochasticEmaTrendConfig as _Config

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "four-hour-stochastic-ema-trend"
V3_INSTRUMENT = "V3TEST-PERP.BINANCE"
V3_BAR = _BarType.from_str("V3TEST-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
    with _patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy fixed 1.0 BTC at the BTCUSDT benchmark-window median close 63939.3.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == pytest.approx(63939.3, rel=1e-3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= {
        c["kind"] for c in manifest["risk_controls"]}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


def _market_bar(high, low, close):
    return _NS(bar_type=V3_BAR, high=_NS(as_double=lambda: high),
               low=_NS(as_double=lambda: low), close=_NS(as_double=lambda: close), ts_event=0)


def _bar_stub(*, long=False, pending=False, action=None, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open, is_long=True)] if long else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(instrument_id=V3_INSTRUMENT, bar_type=V3_BAR, stop_loss_pct=10.0),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _previous_values=(1.0, 1.0, 1.0, 1.0, 1.0),
        _update_series=lambda bar: (2.0, 2.0, 2.0, 2.0, 2.0),
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", _Side.BUY, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


@pytest.fixture
def _action(monkeypatch):
    box = {"value": None}
    monkeypatch.setattr(strategy_module, "signal_action", lambda **kw: box["value"])
    return box


def test_long_stop_from_average_entry_closes_reduce_only_and_latches(_action):
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(100.0, 100.0 - 10.0 + 0.01, 100.0))
    assert calls == []
    _Strategy.on_bar(stub, _market_bar(100.0, 100.0 - 10.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_without_recorded_state_is_protected_from_average_entry(_action):
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    _Strategy.on_bar(stub, _market_bar(200.0, 200.0 * (100.0 - 10.0) / 100.0, 200.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(long=True, open_positions=[])
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.9, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending(_action):
    _action["value"] = "enter_long"
    stub, calls, _ = _bar_stub(pending=True)
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_entry_exit_signal_and_pending_guard(_action):
    _action["value"] = "enter_long"
    stub, calls, _ = _bar_stub()
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("enter", _Side.BUY, 100.0)]
    stub2, calls2, _ = _bar_stub(long=True)
    _Strategy.on_bar(stub2, _market_bar(100.1, 99.9, 100.0))
    assert calls2 == []
    _action["value"] = "exit_long"
    stub3, calls3, _ = _bar_stub(long=True)
    _Strategy.on_bar(stub3, _market_bar(100.1, 99.9, 100.0))
    assert calls3 == [("close", V3_INSTRUMENT, True)]
    _action["value"] = "enter_long"
    stub4, calls4, _ = _bar_stub(pending=True)
    _Strategy.on_bar(stub4, _market_bar(100.1, 99.9, 100.0))
    assert calls4 == []


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.8}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
