import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.low_frequency_fourier_trend_ma import (
    LowFrequencyFourierTrendMaStrategy,
    LowFrequencyFourierTrendMaStrategyConfig,
)
from strategies.low_frequency_fourier_trend_ma.strategy import (
    _FourierTrendSignals,
    _signal_side,
)


class LowFrequencyFourierTrendMaStrategyTests(unittest.TestCase):
    def test_fmz_source_defaults_are_preserved_by_explicit_config(self):
        config = LowFrequencyFourierTrendMaStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.source, "close")
        self.assertEqual(config.slow_ma_period, 200)
        self.assertEqual(config.medium_ma_period, 20)
        self.assertEqual(config.fast_ma_period, 5)
        self.assertTrue(config.use_ma)
        self.assertEqual(config.slow_sinusoid, 1)
        self.assertEqual(config.medium_sinusoid, 2)
        self.assertEqual(config.fast_sinusoid, 3)
        self.assertFalse(config.use_linear_regression)
        self.assertEqual(config.linear_regression_length, 13)
        self.assertEqual(config.linear_regression_offset, 0)
        self.assertEqual(config.lookback_period, 64)
        self.assertEqual(config.take_profit_points, 0.0)
        self.assertEqual(config.stop_loss_points, 0.0)
        self.assertEqual(config.trailing_stop_points, 0.0)
        self.assertEqual(config.trailing_stop_offset_points, 0.0)

    def test_fourier_helper_waits_for_the_full_source_window(self):
        signals = _FourierTrendSignals(3, 2, 1, 4, 1, 2, 3, False, False, 2, 0)

        self.assertIsNone(signals.update(1.0, 1.0))
        self.assertIsNone(signals.update(2.0, 2.0))
        self.assertIsNone(signals.update(3.0, 3.0))
        self.assertIsNotNone(signals.update(4.0, 4.0))

    def test_signal_direction_matches_the_fmz_inequalities(self):
        self.assertEqual(_signal_side((10.0, 11.0, 12.0), 13.0), "long")
        self.assertEqual(_signal_side((10.0, 9.0, 8.0), 7.0), "short")
        self.assertIsNone(_signal_side((10.0, 11.0, 12.0), 9.0))
        self.assertIsNone(_signal_side((10.0, 10.0, 10.0), 10.0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_config = payload["strategy"]
        strategy_config = LowFrequencyFourierTrendMaStrategyConfig(
            **{
                **raw_config,
                "instrument_id": InstrumentId.from_str(raw_config["instrument_id"]),
                "bar_type": BarType.from_str(raw_config["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(strategy_config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), market["bar_type"])
        self.assertEqual(strategy_config.bar_type.instrument_id, strategy_config.instrument_id)
        self.assertGreaterEqual(strategy_config.warmup_days * 24 * 60, 200)
        self.assertGreaterEqual(strategy_config.warmup_days * 24 * 60, strategy_config.lookback_period)

    def test_local_discovery_resolves_exact_package_exports(self):
        descriptor = resolve_strategy(
            "low_frequency_fourier_trend_ma", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.config_cls, LowFrequencyFourierTrendMaStrategyConfig)
        self.assertIs(descriptor.strategy_cls, LowFrequencyFourierTrendMaStrategy)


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

from strategies.low_frequency_fourier_trend_ma import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.LowFrequencyFourierTrendMaStrategy
CONFIG_CLS = strategy_module.LowFrequencyFourierTrendMaStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "low-frequency-fourier-trend-ma"
LEGACY_NOTIONAL = 10000.0 / 100000.0
INVALID = [{"order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_points": -1.0}]
STOP_PARAMS = ["stop_loss_pct"]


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



# --- Risk exit / reversal behaviour (stubbed engine) ---------------------------------
INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_risk_exit_touched", "_latch_exit", "_is_flat"]
LONG_VALUES = (90.0, 100.0, 110.0)    # fast > medium and close 100 > slow 90
SHORT_VALUES = (110.0, 100.0, 90.0)   # fast < medium and close 100 < slow 110


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _stub(*, long=False, short=False, pending=False, values=None, avg_px_open=100.0,
          open_positions=None, **cfg):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    config = dict(instrument_id=INSTRUMENT, stop_loss_pct=3.0, take_profit_points=0.0,
                  stop_loss_points=0.0, trailing_stop_points=0.0, trailing_stop_offset_points=0.0)
    config.update(cfg)
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR,
        instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.1)),
        config=SimpleNamespace(**config),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _trailing_active=False, _trailing_extreme=None,
        _update_signals=lambda bar: values, _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True, values=LONG_VALUES)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == ("long", 100.0)
    state["positions"], state["short"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", "long", 100.0)


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _stub(long=True, values=SHORT_VALUES)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub2, calls2, state2 = _stub(long=True, values=SHORT_VALUES)
    Strategy.on_bar(stub2, _market_bar(100.0, 100.0, 100.0))
    state2["positions"], state2["long"] = [], False
    stub2._has_pending = lambda: True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls2)


def test_percent_stop_from_actual_average_entry_latches_without_entry():
    stub, calls, _ = _stub(long=True, values=SHORT_VALUES)
    Strategy.on_bar(stub, _market_bar(100.0, 97.0 * 1.0000001, 100.0))
    assert not [c for c in calls if c[0] == "cancel"]
    stub, calls, _ = _stub(long=True, values=SHORT_VALUES)
    Strategy.on_bar(stub, _market_bar(100.0, 97.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and not _entries(calls)


def test_short_percent_stop_from_actual_average_entry():
    stub, calls, _ = _stub(short=True)
    Strategy.on_bar(stub, _market_bar(103.0 * 0.9999999, 100.0, 100.0))
    assert not calls
    Strategy.on_bar(stub, _market_bar(103.0, 100.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_point_stop_uses_cached_average_entry():
    stub, calls, _ = _stub(long=True, stop_loss_points=10.0)
    Strategy.on_bar(stub, _market_bar(100.0, 99.0, 99.5))
    assert ("close", INSTRUMENT, True) in calls


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True, values=LONG_VALUES)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert stub._exit_pending is False


def test_same_side_does_not_add_exposure():
    stub, calls, _ = _stub(long=True, values=LONG_VALUES)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert not calls


def test_flat_signal_enters_directly():
    stub, calls, _ = _stub(values=SHORT_VALUES)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0, 100.0))
    assert calls == [("enter", "short", 100.0)]


if __name__ == "__main__":
    unittest.main()
