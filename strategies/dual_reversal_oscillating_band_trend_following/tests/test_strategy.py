import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_reversal_oscillating_band_trend_following import (
    DualReversalOscillatingBandTrendFollowing,
    DualReversalOscillatingBandTrendFollowingConfig,
)
from strategies.dual_reversal_oscillating_band_trend_following.strategy import (
    DualReversalSignalState,
    confirmed_fractal,
    stochastic_value,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualReversalOscillatingBandTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            length=15,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            pattern=1,
            trade_reverse=False,
        )
        strategy = DualReversalOscillatingBandTrendFollowing(config)
        self.assertEqual(strategy.config.length, 15)
        self.assertFalse(strategy.config.trade_reverse)

    def test_raw_stochastic_uses_latest_high_low_window(self):
        value = stochastic_value(
            highs=[10.0, 12.0, 14.0],
            lows=[4.0, 5.0, 6.0],
            closes=[7.0, 9.0, 12.0],
            length=3,
        )
        self.assertAlmostEqual(value, 80.0)

    def test_fractals_are_confirmed_with_source_delay(self):
        self.assertEqual(confirmed_fractal([6.0, 10.0, 7.0, 8.0], 1, upper=True), 10.0)
        self.assertEqual(confirmed_fractal([8.0, 3.0, 7.0, 6.0], 1, upper=False), 3.0)
        self.assertIsNone(confirmed_fractal([6.0, 10.0, 7.0], 1, upper=True))

    def test_combined_signal_requires_component_agreement(self):
        state = DualReversalSignalState(
            length=2,
            k_smoothing=1,
            d_length=2,
            level=50.0,
            pattern=1,
            trade_reverse=False,
        )
        state.reversal_position = 1
        state.band_position = -1
        desired = state.update(12.0, 8.0, 10.0)
        self.assertNotEqual(state.reversal_position, state.band_position)
        self.assertEqual(desired, 0)

    def test_source_signal_direction_and_reverse_option(self):
        short_bars = [
            (12.0, 8.0, 10.0),
            (10.0, 5.0, 6.0),
            (11.0, 8.0, 10.0),
            (13.0, 11.0, 12.0),
            (13.0, 9.0, 10.0),
            (15.0, 10.0, 13.0),
            (11.0, 9.0, 10.0),
            (9.0, 3.0, 6.0),
        ]
        normal = DualReversalSignalState(
            length=3,
            k_smoothing=1,
            d_length=2,
            level=50.0,
            pattern=1,
            trade_reverse=False,
        )
        reversed_state = DualReversalSignalState(
            length=3,
            k_smoothing=1,
            d_length=2,
            level=50.0,
            pattern=1,
            trade_reverse=True,
        )
        normal_signals = [normal.update(*bar) for bar in short_bars]
        reversed_signals = [reversed_state.update(*bar) for bar in short_bars]
        self.assertEqual(normal_signals[-1], -1)
        self.assertEqual(reversed_signals[-1], 1)

    def test_default_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_payload = payload["strategy"]
        config = DualReversalOscillatingBandTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            **{
                key: value
                for key, value in strategy_payload.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))

    def test_package_exports_exactly_one_concrete_pair(self):
        import strategies.dual_reversal_oscillating_band_trend_following as package

        configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(configs, [DualReversalOscillatingBandTrendFollowingConfig])
        self.assertEqual(strategies, [DualReversalOscillatingBandTrendFollowing])

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dual_reversal_oscillating_band_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualReversalOscillatingBandTrendFollowing)
        self.assertIs(descriptor.config_cls, DualReversalOscillatingBandTrendFollowingConfig)



import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.dual_reversal_oscillating_band_trend_following import strategy as strategy_module
from strategies.dual_reversal_oscillating_band_trend_following.strategy import DualReversalOscillatingBandTrendFollowing, DualReversalOscillatingBandTrendFollowingConfig


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = DualReversalOscillatingBandTrendFollowing._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=5.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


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
    return DualReversalOscillatingBandTrendFollowingConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualReversalOscillatingBandTrendFollowing(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _blocked_signal=0,
        _advance=lambda bar: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_defer_flip"):
        setattr(stub, name, MethodType(getattr(DualReversalOscillatingBandTrendFollowing, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=1)
    DualReversalOscillatingBandTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    state["positions"] = []
    DualReversalOscillatingBandTrendFollowing.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal=-1)
    DualReversalOscillatingBandTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    DualReversalOscillatingBandTrendFollowing.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(long=True, signal=-1)
    DualReversalOscillatingBandTrendFollowing.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    DualReversalOscillatingBandTrendFollowing.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_stop_latches_and_blocks_same_side_until_stance_changes():
    stub, calls, state = _bar_stub(long=True, signal=1, avg_px_open=100.0)
    DualReversalOscillatingBandTrendFollowing.on_bar(stub, _market_bar(100.5, 95.01, 98.0))
    assert calls == []
    DualReversalOscillatingBandTrendFollowing.on_bar(stub, _market_bar(100.5, 95.0, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._blocked_signal == 1
    state.update(positions=[], long=False)
    DualReversalOscillatingBandTrendFollowing.on_bar(stub, _market_bar(99.0, 98.0, 98.5))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]
    stub._advance = lambda bar: -1
    DualReversalOscillatingBandTrendFollowing.on_bar(stub, _market_bar(99.0, 98.0, 98.5))
    assert calls[-1] == ("enter", OrderSide.SELL, 98.5) and stub._blocked_signal == 0


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    DualReversalOscillatingBandTrendFollowing.on_bar(stub, _market_bar(104.99, 99.0, 101.0))
    assert calls == []
    DualReversalOscillatingBandTrendFollowing.on_bar(stub, _market_bar(105.0, 99.0, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], signal=1)
    DualReversalOscillatingBandTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_neutral_state_clears_block_and_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signal=0)
    stub._blocked_signal = 1
    DualReversalOscillatingBandTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._blocked_signal == 0


def test_same_side_stance_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, signal=1)
    DualReversalOscillatingBandTrendFollowing.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualReversalOscillatingBandTrendFollowing(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
