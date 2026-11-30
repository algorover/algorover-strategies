import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.mean_reversion_atr_trend import MeanReversionAtrTrend
from strategies.mean_reversion_atr_trend import MeanReversionAtrTrendConfig
from strategies.mean_reversion_atr_trend.strategy import _signal_state


class PackageTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self):
        config = MeanReversionAtrTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            atr_stop_length=14,
            atr_stop_multiplier=2.0,
            volatility_length=20,
            drift_length=20,
        )
        strategy = MeanReversionAtrTrend(config)
        self.assertEqual(strategy.config.atr_stop_length, 14)
        self.assertEqual(strategy.config.atr_stop_multiplier, 2.0)
        self.assertEqual(strategy.config.volatility_length, 20)
        self.assertEqual(strategy.config.drift_length, 20)

    def test_signal_accepts_high_or_low_atr_divergence_with_positive_drift(self):
        positive_returns = [0.01] * 20
        high_signal, _ = _signal_state([1.0] * 19 + [10.0], positive_returns, [0.0, 0.0])
        low_signal, _ = _signal_state([10.0] * 19 + [1.0], positive_returns, [0.0, 0.0])
        neutral_signal, _ = _signal_state([1.0] * 20, positive_returns, [0.0, 0.0])
        self.assertTrue(high_signal)
        self.assertTrue(low_signal)
        self.assertFalse(neutral_signal)

    def test_rising_negative_drift_matches_source_or_branch(self):
        signal, drift = _signal_state([1.0] * 19 + [10.0], [-0.01] * 20, [-0.03, -0.02])
        self.assertLess(drift, 0.0)
        self.assertTrue(signal)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = MeanReversionAtrTrendConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            atr_stop_length=strategy_values["atr_stop_length"],
            atr_stop_multiplier=strategy_values["atr_stop_multiplier"],
            volatility_length=strategy_values["volatility_length"],
            drift_length=strategy_values["drift_length"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(
            str(config.instrument_id),
            payload["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(str(config.bar_type), payload["backtest"]["markets"][0]["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.volatility_length * 2)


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

from strategies.mean_reversion_atr_trend import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MeanReversionAtrTrend
CONFIG_CLS = strategy_module.MeanReversionAtrTrendConfig
SIZE_METHOD = "_qty"
SLUG = "mean-reversion-atr-trend"
LEGACY_NOTIONAL = 0.01860175
INVALID = [{"order_fraction": 0.03}, {"atr_stop_multiplier": 0.05},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["atr_stop_multiplier"]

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




# --- Ratcheting-stop / restart behaviour (stubbed engine) ----------------------------------

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_rebuild_stop", "_latch_exit", "_is_flat", "_avg_entry"]


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, signal=False, avg_px_open=100.0, open_positions=None,
              stop_price=0.0, atr=1.0, entry_submitted=False):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    st = {"positions": positions if open_positions is None else open_positions, "long": long}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", bar_type=BAR,
                               atr_stop_multiplier=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"], is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _stop_atr=SimpleNamespace(initialized=atr is not None, value=atr),
        _advance=lambda bar: signal,
        _stop_price=stop_price, _entry_submitted=entry_submitted,
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        _qty=lambda price: 1.0,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("enter", order["order_side"])),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, st


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_signal_enters_through_sizing():
    stub, calls, _ = _bar_stub(signal=True)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY)] and stub._entry_submitted is True


def test_first_bar_after_entry_uses_source_ratchet_not_average_entry():
    stub, calls, _ = _bar_stub(long=True, entry_submitted=True, avg_px_open=100.0, atr=1.0)
    Strategy.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert stub._stop_price == pytest.approx(93.0) and not calls


def test_ratcheting_stop_exits_reduce_only_and_latches_without_entry():
    stub, calls, _ = _bar_stub(long=True, signal=True, stop_price=97.0, entry_submitted=True, atr=10.0)
    Strategy.on_bar(stub, _market_bar(101.0, 97.01, 99.0))
    assert not calls and stub._stop_price == pytest.approx(97.0)
    Strategy.on_bar(stub, _market_bar(101.0, 97.0, 98.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    assert not _entries(calls)


def test_restart_stop_rebuilt_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, atr=5.0)
    Strategy.on_bar(stub, _market_bar(100.0, 90.5, 95.0))
    # seeded at 100 - 2 x 5 = 90; the bar-low candidate 80.5 does not lower it
    assert stub._stop_price == pytest.approx(90.0) and not calls
    Strategy.on_bar(stub, _market_bar(95.0, 90.0, 91.0))
    assert calls[:2] == [("cancel",), ("close", True)]


def test_restart_position_without_recoverable_stop_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert calls[:2] == [("cancel",), ("close", True)] and stub._exit_pending is True
    stub, calls, _ = _bar_stub(long=True, atr=None)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", True) in calls


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, _ = _bar_stub(pending=True, signal=True)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False and _entries(calls) == [("enter", OrderSide.BUY)]


def test_open_position_or_pending_order_blocks_another_entry():
    stub, calls, _ = _bar_stub(long=True, signal=True, stop_price=50.0, entry_submitted=True)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not _entries(calls)
    stub, calls, _ = _bar_stub(pending=True, signal=True)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
