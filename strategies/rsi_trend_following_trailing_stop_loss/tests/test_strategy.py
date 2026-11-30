import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_trend_following_trailing_stop_loss import (
    RsiTrendFollowingTrailingStopLoss,
    RsiTrendFollowingTrailingStopLossConfig,
)
from strategies.rsi_trend_following_trailing_stop_loss.strategy import (
    reversal_exit,
    signal_side,
    trailing_exit_prices,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct(self):
        config = RsiTrendFollowingTrailingStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
            rsi_period=4,
            rsi_ma_period=23,
            long_rsi_threshold=68.0,
            short_rsi_threshold=28.0,
            long_exit_rsi=30.0,
            short_exit_rsi=60.0,
            long_take_profit_1=0.004,
            long_take_profit_2=0.008,
            short_take_profit_1=0.004,
            short_take_profit_2=0.008,
            stop_loss=0.02,
            order_fraction=0.10,
            warmup_days=35,
        )
        strategy = RsiTrendFollowingTrailingStopLoss(config)
        self.assertEqual(strategy.config.rsi_period, 4)
        self.assertEqual(strategy.config.rsi_ma_period, 23)

    def test_signal_uses_rsi_and_ma_slope(self):
        self.assertEqual(signal_side(69.0, 55.0, 54.0, 68.0, 28.0), "long")
        self.assertEqual(signal_side(27.0, 45.0, 46.0, 68.0, 28.0), "short")
        self.assertIsNone(signal_side(68.0, 55.0, 54.0, 68.0, 28.0))
        self.assertIsNone(signal_side(27.0, 46.0, 45.0, 68.0, 28.0))

    def test_reversal_exits_preserve_strict_boundaries(self):
        self.assertTrue(reversal_exit("long", 29.9, 30.0, 60.0))
        self.assertFalse(reversal_exit("long", 30.0, 30.0, 60.0))
        self.assertTrue(reversal_exit("short", 60.1, 30.0, 60.0))
        self.assertFalse(reversal_exit("short", 60.0, 30.0, 60.0))

    def test_trailing_exit_prices_use_completed_bar_extremes(self):
        prices = trailing_exit_prices(110.0, 100.0, 0.004, 0.008, 0.004, 0.008, 0.02)
        self.assertAlmostEqual(prices["long_take_profit_1"], 110.44)
        self.assertAlmostEqual(prices["long_take_profit_2"], 110.88)
        self.assertAlmostEqual(prices["long_stop"], 98.0)
        self.assertAlmostEqual(prices["short_take_profit_1"], 99.6)
        self.assertAlmostEqual(prices["short_take_profit_2"], 99.2)
        self.assertAlmostEqual(prices["short_stop"], 112.2)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = RsiTrendFollowingTrailingStopLossConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            }
        )
        market_types = {market["bar_type"] for market in payload["backtest"]["markets"]}
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertIn(str(config.bar_type), market_types)
        self.assertGreaterEqual(config.warmup_days, config.rsi_period + config.rsi_ma_period)
        self.assertLess(config.long_take_profit_1, config.long_take_profit_2)
        self.assertLess(config.short_take_profit_1, config.short_take_profit_2)

    def test_discovery_and_marketplace_version(self):
        descriptor = resolve_strategy(
            "rsi_trend_following_trailing_stop_loss",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RsiTrendFollowingTrailingStopLoss)
        self.assertIs(descriptor.config_cls, RsiTrendFollowingTrailingStopLossConfig)
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")



# --- Strategy Refactor V3 contract -------------------------------------------------
import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.rsi_trend_following_trailing_stop_loss import strategy as strategy_module
from strategies.rsi_trend_following_trailing_stop_loss.strategy import RsiTrendFollowingTrailingStopLoss, RsiTrendFollowingTrailingStopLossConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "rsi-trend-following-trailing-stop-loss"


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = RsiTrendFollowingTrailingStopLoss._entry_quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = base["initial_capital"] * 1.0 * base["order_fraction"] / (100.0 * 2.0)
    assert one == pytest.approx(expected, abs=0.01)
    assert two == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    return RsiTrendFollowingTrailingStopLossConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.2}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"stop_loss": 0.00001}, {"stop_loss": 1.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RsiTrendFollowingTrailingStopLoss(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiTrendFollowingTrailingStopLoss(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    c = strategy.config
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.1)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    allowed = {"name", "path", "role", "value_source", "editable", "value_type", "unit",
               "constraints", "description"}
    for definition in definitions.values():
        assert set(definition) <= allowed
        assert definition["value_type"] in {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct", "stop_loss"):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(item) <= 256 for item in manifest["limitations"] + manifest["capabilities"])


from collections import deque

INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = _BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, rsi=50.0, falling=False,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0,
                               rsi_ma_period=2, long_rsi_threshold=68.0,
                               short_rsi_threshold=28.0, long_exit_rsi=30.0,
                               short_exit_rsi=60.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _rsi=SimpleNamespace(update_raw=lambda close: None, initialized=True, value=rsi),
        _rsi_values=deque([rsi], maxlen=2),
        _previous_rsi_ma=(rsi - 5.0) if not falling else (rsi + 50.0),
        _pending_entry_side=None, _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        _replace_exit_orders=lambda bar, side: calls.append(("replace", side)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_avg_entry", "_loss_exit_hit", "_latch_exit", "_is_flat", "_position_side"):
        setattr(stub, name, MethodType(getattr(RsiTrendFollowingTrailingStopLoss, name), stub))
    return stub, calls, state


def _run(stub, bar):
    RsiTrendFollowingTrailingStopLoss._advance(stub, bar, True)


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True)
    _run(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == [("replace", "long")]
    stub, calls, _ = _bar_stub(long=True)
    _run(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_rebuilds_protection_from_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=200.0)
    _run(stub, _market_bar(219.0, 199.0, 210.0))
    assert calls == [("replace", "short")]
    _run(stub, _market_bar(220.0, 199.0, 210.0))
    assert calls[-2:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, rsi=80.0)
    stub._exit_pending = True
    stub._pending_entry_side = "long"
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and stub._pending_entry_side is None
    assert not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    stub._previous_rsi_ma = 70.0
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", "long", 100.0)


def test_reversal_closes_first_and_opens_on_later_flat_bar():
    stub, calls, state = _bar_stub(long=True, rsi=10.0, falling=True)
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._pending_entry_side == "short"
    state.update(long=False, positions=[])
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls[-1] == ("enter", "short", 100.0)


def test_enter_skips_while_order_pending():
    stub = SimpleNamespace(_has_pending=lambda: True,
                           _entry_quantity=lambda price: pytest.fail("sized while pending"))
    RsiTrendFollowingTrailingStopLoss._enter(stub, "long", 100.0)


def test_resting_exit_orders_are_reduce_only_and_sized_from_position():
    submitted = []
    position = SimpleNamespace(quantity=SimpleNamespace(as_double=lambda: 3.0))
    qty = lambda value: SimpleNamespace(as_double=lambda: value)
    factory = SimpleNamespace(
        limit=lambda **kw: ("limit", kw["quantity"].as_double(), kw["reduce_only"]),
        stop_market=lambda **kw: ("stop", kw["quantity"].as_double(), kw["reduce_only"]),
    )
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, long_take_profit_1=0.004,
                               long_take_profit_2=0.008, short_take_profit_1=0.004,
                               short_take_profit_2=0.008, stop_loss=0.02),
        instrument=SimpleNamespace(make_qty=lambda raw, round_down=True: qty(int(raw * 100) / 100),
                                   make_price=lambda p: p),
        cache=SimpleNamespace(positions_open=lambda **kw: [position]),
        cancel_all_orders=lambda i: None,
        order_factory=factory,
        submit_order=submitted.append,
    )
    RsiTrendFollowingTrailingStopLoss._replace_exit_orders(stub, _market_bar(101.0, 99.0, 100.0), "long")
    assert submitted == [("limit", 1.5, True), ("limit", 1.5, True), ("stop", 3.0, True)]
