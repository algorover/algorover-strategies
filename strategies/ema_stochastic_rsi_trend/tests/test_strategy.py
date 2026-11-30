import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.ema_stochastic_rsi_trend as package
from strategies.ema_stochastic_rsi_trend import EmaStochasticRsiTrend
from strategies.ema_stochastic_rsi_trend import EmaStochasticRsiTrendConfig
from strategies.ema_stochastic_rsi_trend.strategy import evaluate_ema_cross


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = EmaStochasticRsiTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.fast_ema_length, 12)
        self.assertEqual(config.slow_ema_length, 25)
        self.assertEqual(config.consolidated_ema_length, 25)
        self.assertEqual(config.smooth_k, 3)
        self.assertEqual(config.smooth_d, 3)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.stochastic_length, 14)
        self.assertEqual(config.upper_band, 80)
        self.assertEqual(config.middle_band, 50)
        self.assertEqual(config.lower_band, 20)
        self.assertEqual(config.moving_average_length, 200)

    def test_crossovers_preserve_source_direction(self):
        self.assertEqual(
            evaluate_ema_cross(
                previous_fast_ema=99.0,
                previous_slow_ema=100.0,
                fast_ema=101.0,
                slow_ema=100.0,
            ),
            (True, False),
        )
        self.assertEqual(
            evaluate_ema_cross(
                previous_fast_ema=101.0,
                previous_slow_ema=100.0,
                fast_ema=99.0,
                slow_ema=100.0,
            ),
            (False, True),
        )

    def test_equal_previous_values_follow_pine_cross_semantics(self):
        self.assertEqual(
            evaluate_ema_cross(
                previous_fast_ema=100.0,
                previous_slow_ema=100.0,
                fast_ema=101.0,
                slow_ema=100.0,
            ),
            (True, False),
        )
        self.assertEqual(
            evaluate_ema_cross(
                previous_fast_ema=100.0,
                previous_slow_ema=100.0,
                fast_ema=99.0,
                slow_ema=100.0,
            ),
            (False, True),
        )

    def test_non_crossing_regimes_do_not_repeat_entries(self):
        self.assertEqual(
            evaluate_ema_cross(
                previous_fast_ema=101.0,
                previous_slow_ema=100.0,
                fast_ema=102.0,
                slow_ema=100.0,
            ),
            (False, False),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_data = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_data["instrument_id"])
        bar_type = BarType.from_str(strategy_data["bar_type"])
        config = EmaStochasticRsiTrendConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            fast_ema_length=strategy_data["fast_ema_length"],
            slow_ema_length=strategy_data["slow_ema_length"],
            consolidated_ema_length=strategy_data["consolidated_ema_length"],
            smooth_k=strategy_data["smooth_k"],
            smooth_d=strategy_data["smooth_d"],
            rsi_length=strategy_data["rsi_length"],
            stochastic_length=strategy_data["stochastic_length"],
            upper_band=strategy_data["upper_band"],
            middle_band=strategy_data["middle_band"],
            lower_band=strategy_data["lower_band"],
            moving_average_length=strategy_data["moving_average_length"],
            warmup_days=strategy_data["warmup_days"],
            stop_loss_pct=strategy_data["stop_loss_pct"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
        )

        self.assertIsInstance(EmaStochasticRsiTrend(config), EmaStochasticRsiTrend)
        self.assertTrue(str(bar_type).startswith(f"{instrument_id}-"))
        self.assertLess(config.fast_ema_length, config.slow_ema_length)
        self.assertLess(config.lower_band, config.middle_band)
        self.assertLess(config.middle_band, config.upper_band)
        self.assertGreaterEqual(config.warmup_days, config.moving_average_length)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_data["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_data["bar_type"])
        self.assertFalse(payload["backtest"]["download"])

    def test_package_exports_exact_strategy_pair(self):
        self.assertEqual(
            package.__all__,
            ["EmaStochasticRsiTrend", "EmaStochasticRsiTrendConfig"],
        )
        self.assertTrue(issubclass(EmaStochasticRsiTrendConfig, StrategyConfig))
        self.assertTrue(issubclass(EmaStochasticRsiTrend, Strategy))

    def test_marketplace_version_and_identity(self):
        manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertEqual(manifest["slug"], "ema-stochastic-rsi-trend")
        self.assertRegex(manifest["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(manifest["taxonomy"]["directionality"], "long_short")


# --- V3 header -----------------------------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.ema_stochastic_rsi_trend import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Strategy = strategy_module.EmaStochasticRsiTrend
CONFIG_CLS = strategy_module.EmaStochasticRsiTrendConfig
SIZE_METHOD = "_qty"
SLUG = "ema-stochastic-rsi-trend"
LEGACY_NOTIONAL = 0.0186057
STOP_PARAM = "stop_loss_pct"
INVALID = [{'order_fraction': 0.05}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0},
           {'max_total_exposure_fraction': 1.5, 'order_fraction': 0.02}]


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAM (stop parameter name).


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
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds



BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0, take_profit_pct=50.0,
                               allow_long=True, allow_short=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _signals=lambda bar: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    Strategy.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=(True, False))
    Strategy.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signals=(True, False))
    Strategy.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_stop_loss_cancels_and_closes_reduce_only_without_flip():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True), avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(101.0, 95.0, 95.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(104.99, 99.0, 104.0))
    assert calls == []
    Strategy.on_bar(stub, _market_bar(105.0, 99.0, 104.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
