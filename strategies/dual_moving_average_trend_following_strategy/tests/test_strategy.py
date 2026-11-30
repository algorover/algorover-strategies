import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_trend_following_strategy import (
    DualMovingAverageTrendFollowingStrategy,
    DualMovingAverageTrendFollowingStrategyConfig,
)


class DualMovingAverageTrendFollowingStrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")

    def _strategy(self, **overrides) -> DualMovingAverageTrendFollowingStrategy:
        values = {
            "instrument_id": self.instrument_id,
            "bar_type": self.bar_type,
            "short_period": 2,
            "long_period": 3,
        }
        values.update(overrides)
        return DualMovingAverageTrendFollowingStrategy(
            DualMovingAverageTrendFollowingStrategyConfig(**values),
        )

    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DualMovingAverageTrendFollowingStrategyConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            short_period=14,
            long_period=21,
            order_fraction=1.0,
            warmup_days=43,
        )
        self.assertEqual(config.short_period, 14)
        self.assertEqual(config.long_period, 21)
        self.assertEqual(config.order_fraction, 1.0)

    def test_two_consecutive_closes_set_bullish_agreement(self) -> None:
        strategy = self._strategy()
        self.assertEqual(strategy._advance_trends(10.0, 8.0, 10.0), 0)
        self.assertEqual(strategy._advance_trends(11.0, 9.0, 11.0), 1)

    def test_two_consecutive_closes_reverse_to_bearish_agreement(self) -> None:
        strategy = self._strategy()
        bars = [
            (10.0, 8.0, 10.0),
            (11.0, 9.0, 11.0),
            (10.0, 7.0, 7.0),
            (9.0, 6.0, 6.0),
        ]
        signals = [strategy._advance_trends(*bar) for bar in bars]
        self.assertEqual(signals, [0, 1, 1, -1])

    def test_disagreement_holds_position_without_new_signal(self) -> None:
        strategy = self._strategy(short_period=2, long_period=4)
        bars = [
            (10.0, 8.0, 10.0),
            (11.0, 9.0, 11.0),
            (11.0, 9.8, 9.7),
            (10.0, 9.6, 9.5),
        ]
        signals = [strategy._advance_trends(*bar) for bar in bars]
        self.assertEqual(signals[:2], [0, 1])
        self.assertEqual(signals[2:], [1, 0])
        self.assertEqual(strategy._short_trend.direction, -1)
        self.assertEqual(strategy._long_trend.direction, 1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(strategy_data.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_data.pop("bar_type"))
        config = DualMovingAverageTrendFollowingStrategyConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_data,
        )
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreater(config.long_period, config.short_period)
        self.assertGreaterEqual(config.warmup_days, config.long_period + 1)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dual_moving_average_trend_following_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
CLS = DualMovingAverageTrendFollowingStrategy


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
        result = CLS._quantity(stub, 100.0)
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
    assert one == pytest.approx(50000.0 * 1.0 * _preset()["strategy"]["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-moving-average-trend-following-strategy"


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signal=0, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance_trends=lambda high, low, close: signal,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=1)
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal=-1)
    CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signal=-1)
    CLS.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending_orders = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_uses_scaled_actual_average_entry_without_reversal():
    stub, calls, _ = _bar_stub(long=True, signal=-1, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(101.0, 90.0, 90.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, signal=-1, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(109.9, 99.0, 105.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=1)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_or_no_signal_does_not_trade():
    stub, calls, _ = _bar_stub(long=True, signal=1)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(signal=0)
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualMovingAverageTrendFollowingStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"short_period": 21},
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
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy notional_fraction 1.0 == leverage x order_fraction.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    assert profile["shorting_required"] is True
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
