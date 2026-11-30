import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.macd_momentum_indicator_backtest_strategy.strategy import MACDMomentumIndicatorBacktestStrategy
from strategies.macd_momentum_indicator_backtest_strategy.strategy import MACDMomentumIndicatorBacktestStrategyConfig


class MACDMomentumIndicatorBacktestStrategyTest(unittest.TestCase):
    def test_source_defaults_are_representable(self) -> None:
        config = MACDMomentumIndicatorBacktestStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_period=14,
            rsi_oversold=30.0,
            rsi_overbought=70.0,
            rsi_lookback=7,
            macd_fast_period=12,
            macd_slow_period=26,
            macd_signal_period=9,
            long_stop_loss_pct=15.0,
            short_stop_loss_pct=15.0,
        )

        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.rsi_lookback, 7)
        self.assertEqual(config.macd_fast_period, 12)
        self.assertEqual(config.macd_slow_period, 26)
        self.assertEqual(config.macd_signal_period, 9)
        self.assertEqual(config.long_stop_loss_pct, 15.0)
        self.assertEqual(config.short_stop_loss_pct, 15.0)

    def test_signal_direction_matches_macd_and_prior_rsi_cross(self) -> None:
        self.assertEqual(
            MACDMomentumIndicatorBacktestStrategy._signal_side(
                previous_delta=-0.1,
                delta=0.1,
                oversold_cross_seen=True,
                overbought_cross_seen=False,
            ),
            OrderSide.BUY,
        )
        self.assertEqual(
            MACDMomentumIndicatorBacktestStrategy._signal_side(
                previous_delta=0.1,
                delta=-0.1,
                oversold_cross_seen=False,
                overbought_cross_seen=True,
            ),
            OrderSide.SELL,
        )

    def test_signal_requires_matching_rsi_confirmation(self) -> None:
        self.assertIsNone(
            MACDMomentumIndicatorBacktestStrategy._signal_side(
                previous_delta=-0.1,
                delta=0.1,
                oversold_cross_seen=False,
                overbought_cross_seen=True,
            ),
        )

    def test_stop_direction_and_percentage_match_source(self) -> None:
        self.assertTrue(
            MACDMomentumIndicatorBacktestStrategy._stop_triggered(
                is_long=True,
                is_short=False,
                entry_price=100.0,
                low=85.0,
                high=101.0,
                long_stop_loss_pct=15.0,
                short_stop_loss_pct=15.0,
            ),
        )
        self.assertTrue(
            MACDMomentumIndicatorBacktestStrategy._stop_triggered(
                is_long=False,
                is_short=True,
                entry_price=100.0,
                low=99.0,
                high=115.0,
                long_stop_loss_pct=15.0,
                short_stop_loss_pct=15.0,
            ),
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = MACDMomentumIndicatorBacktestStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )

        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertLess(config.macd_fast_period, config.macd_slow_period)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertGreaterEqual(config.warmup_days * 24, config.macd_slow_period + config.macd_signal_period)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.macd_momentum_indicator_backtest_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MACDMomentumIndicatorBacktestStrategy
CONFIG_CLS = strategy_module.MACDMomentumIndicatorBacktestStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "macd-momentum-indicator-backtest-strategy"
LEGACY_NOTIONAL = 0.00061133
INVALID = [{"order_fraction": 0.001}, {"long_stop_loss_pct": 0.05}, {"short_stop_loss_pct": 0.05},
           {"long_stop_loss_pct": 100.0}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["long_stop_loss_pct", "short_stop_loss_pct"]

# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds




# --- Reversal / loss-exit behaviour (stubbed engine) ---------------------------------

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_latch_exit", "_is_flat", "_avg_entry"]


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, side=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    st = {"positions": positions if open_positions is None else open_positions,
          "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", bar_type=BAR,
                               long_stop_loss_pct=15.0, short_stop_loss_pct=15.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"],
                                  is_net_short=lambda i: st["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _update_signal_state=lambda close: side,
        _stop_triggered=Strategy._stop_triggered,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, st


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _closed(stub):
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))


def test_flat_signal_enters_directly():
    stub, calls, _ = _bar_stub(side=OrderSide.BUY)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _bar_stub(side=OrderSide.SELL)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, st = _bar_stub(short=True, side=OrderSide.BUY)
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("close", True)] and stub._deferred_entry == (OrderSide.BUY, 100.0)
    st["positions"], st["short"] = [], False
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.SELL)
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    _closed(stub)
    assert not _entries(calls)
    stub2, calls2, st2 = _bar_stub(long=True, side=OrderSide.SELL)
    Strategy.on_bar(stub2, _market_bar(100.5, 99.5, 100.0))
    st2["positions"], st2["long"] = [], False
    stub2._has_pending = lambda: True
    _closed(stub2)
    assert not _entries(calls2)


def test_percent_stop_uses_actual_average_entry_and_latches_without_entry():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.SELL, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, 85.01, 90.0))
    assert ("cancel",) not in calls
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.SELL, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, 85.0, 90.0))  # exact boundary
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(115.0, 100.0, 110.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.BUY, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", True) in calls and stub._exit_pending is True and not _entries(calls)


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, _ = _bar_stub(pending=True, side=OrderSide.BUY)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False and _entries(calls)[-1][1] == OrderSide.BUY


def test_same_side_signal_does_not_add_exposure_and_pending_blocks_entry():
    stub, calls, _ = _bar_stub(long=True, side=OrderSide.BUY)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
    stub, calls, _ = _bar_stub(pending=True, side=OrderSide.BUY)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
