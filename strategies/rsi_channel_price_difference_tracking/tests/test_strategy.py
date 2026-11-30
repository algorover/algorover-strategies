import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_channel_price_difference_tracking import RsiChannelPriceDifferenceTrackingStrategy
from strategies.rsi_channel_price_difference_tracking import RsiChannelPriceDifferenceTrackingStrategyConfig
from strategies.rsi_channel_price_difference_tracking.strategy import _HullMovingAverage
from strategies.rsi_channel_price_difference_tracking.strategy import source_signals


class RsiChannelPriceDifferenceTrackingStrategyTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair_and_discovers(self) -> None:
        package = __import__(
            "strategies.rsi_channel_price_difference_tracking",
            fromlist=["__all__"],
        )
        self.assertEqual(
            package.__all__,
            [
                "RsiChannelPriceDifferenceTrackingStrategy",
                "RsiChannelPriceDifferenceTrackingStrategyConfig",
            ],
        )
        self.assertTrue(issubclass(RsiChannelPriceDifferenceTrackingStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(RsiChannelPriceDifferenceTrackingStrategy, Strategy))
        descriptor = resolve_strategy(
            "rsi_channel_price_difference_tracking",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, RsiChannelPriceDifferenceTrackingStrategy)
        self.assertIs(descriptor.config_cls, RsiChannelPriceDifferenceTrackingStrategyConfig)

    def test_explicit_source_defaults_construct(self) -> None:
        config = RsiChannelPriceDifferenceTrackingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_period=13,
            upper=55.0,
            lower=45.0,
            overbought=70.0,
            oversold=30.0,
            hma_period=3,
            warmup_days=1,
        )
        self.assertIsInstance(RsiChannelPriceDifferenceTrackingStrategy(config), Strategy)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads((package_path / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = RsiChannelPriceDifferenceTrackingStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.lower, config.upper)
        self.assertLess(config.oversold, config.overbought)
        self.assertGreaterEqual(config.warmup_days * 24, config.rsi_period + config.hma_period)

    def test_source_signal_direction_and_position_lifecycle(self) -> None:
        common = {
            "high": 102.0,
            "low": 100.0,
            "previous_high_rsi": 44.0,
            "high_rsi": 46.0,
            "previous_low_rsi": 56.0,
            "low_rsi": 54.0,
            "upper": 55.0,
            "lower": 45.0,
            "overbought": 70.0,
            "oversold": 30.0,
        }
        self.assertEqual(
            source_signals(
                **common,
                close=100.5,
                previous_close_rsi=71.0,
                close_rsi=69.0,
                median_rsi=71.0,
                position_side=0,
            ),
            (True, False, False),
        )
        self.assertEqual(
            source_signals(
                **common,
                close=101.5,
                previous_close_rsi=29.0,
                close_rsi=31.0,
                median_rsi=29.0,
                position_side=0,
            ),
            (False, True, False),
        )
        self.assertEqual(
            source_signals(
                **common,
                close=100.5,
                previous_close_rsi=69.0,
                close_rsi=71.0,
                median_rsi=50.0,
                position_side=1,
            ),
            (False, False, True),
        )

    def test_hma_period_three_matches_pine_weighting(self) -> None:
        hma = _HullMovingAverage(3)
        self.assertIsNone(hma.update(1.0))
        self.assertIsNone(hma.update(2.0))
        self.assertIsNone(hma.update(3.0))
        self.assertAlmostEqual(hma.update(4.0), 4.333333333333333)

    def test_assigned_marketplace_version_is_preserved(self) -> None:
        package_path = Path(__file__).parents[1]
        marketplace = json.loads((package_path / "marketplace.json").read_text(encoding="utf-8"))
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")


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

from strategies.rsi_channel_price_difference_tracking import strategy as strategy_module
from strategies.rsi_channel_price_difference_tracking.strategy import RsiChannelPriceDifferenceTrackingStrategy, RsiChannelPriceDifferenceTrackingStrategyConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "rsi-channel-price-difference-tracking"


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
        result = RsiChannelPriceDifferenceTrackingStrategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
            "max_equivalent_leverage"} <= {k.arg for k in calls[0].keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return RsiChannelPriceDifferenceTrackingStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiChannelPriceDifferenceTrackingStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = _BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
Strategy_ = RsiChannelPriceDifferenceTrackingStrategy


def _bar_stub(*, long=False, short=False, pending=False, decisions=(False, False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    live = {"positions": positions if open_positions is None else open_positions,
            "pending": pending, "sides": []}

    def _update(bar, *, position_side):
        live["sides"].append(position_side)
        return decisions

    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=8.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False,
        _update_signal_state=_update,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(Strategy_, name), stub))
    return stub, calls, live


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_buy_and_sell_signals_enter_through_sizing():
    stub, calls, live = _bar_stub(decisions=(True, False, False))
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(decisions=(False, True, False))
    Strategy_.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert calls2 == [("enter", OrderSide.SELL, 100.0)]
    assert live["sides"] == [0]


def test_source_exit_closes_reduce_only_and_uses_portfolio_side():
    stub, calls, live = _bar_stub(short=True, decisions=(False, False, True))
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert live["sides"] == [-1]


def test_stop_loss_uses_actual_average_entry_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    Strategy_.on_bar(stub, _market_bar(101.0, 92.01, 95.0))
    assert calls == []
    Strategy_.on_bar(stub, _market_bar(101.0, 92.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_and_restart_rebuild_from_average_entry():
    # No per-entry state is stored: after a restart the stop derives from avg_px_open.
    stub, calls, _ = _bar_stub(short=True, avg_px_open=2000.0)
    Strategy_.on_bar(stub, _market_bar(2159.0, 1990.0, 2100.0))
    assert calls == []
    Strategy_.on_bar(stub, _market_bar(2160.0, 1990.0, 2100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, live = _bar_stub(pending=True, decisions=(True, False, False))
    stub._exit_pending = True
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_no_entry_while_in_position_or_order_pending():
    stub, calls, _ = _bar_stub(long=True, decisions=(True, True, False))
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, decisions=(True, False, False))
    Strategy_.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy_(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
