import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_index_etf_trend_following import MomentumIndexEtfTrendFollowing
from strategies.momentum_index_etf_trend_following import MomentumIndexEtfTrendFollowingConfig
from strategies.momentum_index_etf_trend_following.strategy import moving_average_slope_degrees
from strategies.momentum_index_etf_trend_following.strategy import trend_signal


class MomentumIndexEtfTrendFollowingTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = MomentumIndexEtfTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_sma_period=50,
            slow_sma_period=150,
            bullish_slope_deg=5.0,
            bearish_slope_deg=-5.0,
            atr_period=14,
            initial_capital=50000.0,
            order_fraction=1.0,
            warmup_days=7,
        )
        strategy = MomentumIndexEtfTrendFollowing(config)
        self.assertEqual(strategy.config.fast_sma_period, 50)
        self.assertEqual(strategy.config.slow_sma_period, 150)
        self.assertEqual(strategy.config.atr_period, 14)
        self.assertEqual(strategy.config.order_fraction, 1.0)

    def test_signal_preserves_long_entry_and_exit_direction(self):
        self.assertEqual(trend_signal(112.0, 99.0, 100.0, 110.0, 101.0, 6.0, 5.0, -5.0), 1)
        self.assertEqual(trend_signal(90.0, 101.0, 100.0, 99.0, 100.0, 1.0, 5.0, -5.0), -1)
        self.assertEqual(trend_signal(105.0, 101.0, 100.0, 102.0, 101.0, -6.0, 5.0, -5.0), -1)
        self.assertEqual(trend_signal(105.0, 101.0, 100.0, 102.0, 101.0, 5.0, 5.0, -5.0), 0)

    def test_slope_matches_source_math(self):
        self.assertAlmostEqual(moving_average_slope_degrees(100.0, 101.0, 10.0), 5.7105931375)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        config = MomentumIndexEtfTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            fast_sma_period=values["fast_sma_period"],
            slow_sma_period=values["slow_sma_period"],
            bullish_slope_deg=values["bullish_slope_deg"],
            bearish_slope_deg=values["bearish_slope_deg"],
            atr_period=values["atr_period"],
            stop_loss_pct=values["stop_loss_pct"],
            initial_capital=values["initial_capital"],
            leverage=values["leverage"],
            order_fraction=values["order_fraction"],
            max_equivalent_leverage=values["max_equivalent_leverage"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
            warmup_days=values["warmup_days"],
        )
        self.assertLess(config.fast_sma_period, config.slow_sma_period)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        market = preset["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))
        self.assertFalse(preset["backtest"]["download"])

    def test_local_discovery_resolves_package(self):
        resolved = resolve_strategy("momentum_index_etf_trend_following", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIsNotNone(resolved)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.momentum_index_etf_trend_following import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MomentumIndexEtfTrendFollowing
SLUG = "momentum-index-etf-trend-following"
V3_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return strategy_module.MomentumIndexEtfTrendFollowingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'max_total_exposure_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
    {'fast_sma_period': 200},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _advance=lambda bar: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(close), low=value(low), close=value(close),
                           volume=value(1.0))


BUY, SELL = (True, False), (False, True)


def test_buy_signal_enters_long_when_flat():
    stub, calls, _ = _bar_stub(signals=BUY)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_sell_signal_closes_long_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signals=SELL)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]


def test_stop_loss_boundary_from_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, signals=BUY, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(97.01, 98.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(97.0, 98.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    CLS.on_bar(stub, _market_bar(194.5, 195.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(194.0, 195.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_unexpected_short_is_closed_not_held():
    stub, calls, _ = _bar_stub(short=True, signals=BUY)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=BUY)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_held_long_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=BUY)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
