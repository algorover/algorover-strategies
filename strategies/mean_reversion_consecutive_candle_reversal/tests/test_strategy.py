import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.mean_reversion_consecutive_candle_reversal import (
    MeanReversionConsecutiveCandleReversal,
)
from strategies.mean_reversion_consecutive_candle_reversal import (
    MeanReversionConsecutiveCandleReversalConfig,
)
from strategies.mean_reversion_consecutive_candle_reversal.strategy import signal_state
from strategies.mean_reversion_consecutive_candle_reversal.strategy import (
    update_consecutive_counts,
)


class MeanReversionConsecutiveCandleReversalTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        self.assertTrue(
            issubclass(MeanReversionConsecutiveCandleReversalConfig, StrategyConfig)
        )
        self.assertTrue(issubclass(MeanReversionConsecutiveCandleReversal, Strategy))

    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = MeanReversionConsecutiveCandleReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(config.buy_trigger, 3)
        self.assertEqual(config.sell_trigger, 3)
        self.assertFalse(config.use_ema_filter)
        self.assertEqual(config.ema_period, 200)
        self.assertEqual(config.stop_loss_pct, 8.0)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_config = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        self.assertEqual(strategy_config["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy_config["bar_type"], market["bar_type"])
        loaded = MeanReversionConsecutiveCandleReversalConfig(
            instrument_id=InstrumentId.from_str(strategy_config["instrument_id"]),
            bar_type=BarType.from_str(strategy_config["bar_type"]),
            buy_trigger=strategy_config["buy_trigger"],
            sell_trigger=strategy_config["sell_trigger"],
            use_ema_filter=strategy_config["use_ema_filter"],
            ema_period=strategy_config["ema_period"],
            stop_loss_pct=strategy_config["stop_loss_pct"],
            warmup_days=strategy_config["warmup_days"],
        )
        self.assertGreaterEqual(loaded.warmup_days * 24, loaded.ema_period)

    def test_consecutive_counts_reset_on_opposite_or_equal_close(self) -> None:
        above, below = update_consecutive_counts(None, 100.0, 0, 0)
        self.assertEqual((above, below), (0, 0))
        above, below = update_consecutive_counts(100.0, 99.0, above, below)
        above, below = update_consecutive_counts(99.0, 98.0, above, below)
        above, below = update_consecutive_counts(98.0, 97.0, above, below)
        self.assertEqual((above, below), (0, 3))
        self.assertEqual(update_consecutive_counts(97.0, 97.0, above, below), (0, 0))
        self.assertEqual(update_consecutive_counts(97.0, 98.0, above, below), (1, 0))

    def test_entry_exit_direction_and_optional_ema_filter(self) -> None:
        self.assertEqual(signal_state(0, 3, 90.0, 100.0, 3, 3, False), (True, False))
        self.assertEqual(signal_state(0, 3, 90.0, 100.0, 3, 3, True), (False, False))
        self.assertEqual(signal_state(0, 3, 101.0, 100.0, 3, 3, True), (True, False))
        self.assertEqual(signal_state(3, 0, 101.0, 100.0, 3, 3, False), (False, True))

    def test_local_discovery_resolves_strategy(self) -> None:
        resolved = resolve_strategy(
            "mean_reversion_consecutive_candle_reversal", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, MeanReversionConsecutiveCandleReversal)
        self.assertIs(resolved.config_cls, MeanReversionConsecutiveCandleReversalConfig)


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

from strategies.mean_reversion_consecutive_candle_reversal import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MeanReversionConsecutiveCandleReversal
CONFIG_CLS = strategy_module.MeanReversionConsecutiveCandleReversalConfig
SIZE_METHOD = "_qty"
SLUG = "mean-reversion-consecutive-candle-reversal"
LEGACY_NOTIONAL = 2.0
INVALID = [{"order_fraction": 0.2}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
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




# --- Loss-exit behaviour (stubbed engine) ---------------------------------------------

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_stop_hit", "_latch_exit", "_avg_entry", "_update_bar_state", "_has_pending_orders"]


def _market_bar(low, close):
    return SimpleNamespace(bar_type=BAR,
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
              below=0, above=0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", bar_type=BAR, stop_loss_pct=8.0,
                               use_ema_filter=False, buy_trigger=3, sell_trigger=3),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        ema=SimpleNamespace(update_raw=lambda v: None, value=0.0, initialized=True),
        previous_close=None, above_count=above, below_count=below,
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=lambda close: calls.append(("enter", close)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_lower_close_streak_enters_when_flat_and_not_pending():
    stub, calls, _ = _bar_stub()
    stub.previous_close = 101.0
    stub.below_count = 2
    Strategy.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("enter", 100.0)]
    stub, calls, _ = _bar_stub(pending=True)
    stub.previous_close = 101.0
    stub.below_count = 2
    Strategy.on_bar(stub, _market_bar(99.0, 100.0))
    assert not calls


def test_long_does_not_add_exposure_on_new_streak():
    stub, calls, _ = _bar_stub(long=True)
    stub.previous_close = 101.0
    stub.below_count = 2
    Strategy.on_bar(stub, _market_bar(99.0, 100.0))
    assert not calls


def test_percent_stop_uses_actual_average_entry_and_latches():
    stub, calls, _ = _bar_stub(long=True)
    Strategy.on_bar(stub, _market_bar(92.01, 95.0))
    assert not calls
    stub, calls, _ = _bar_stub(long=True)
    stub.previous_close = 101.0
    stub.below_count = 5
    Strategy.on_bar(stub, _market_bar(92.0, 93.0))  # exact boundary, entry signal also true
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True


def test_restart_stop_rebuilt_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    Strategy.on_bar(stub, _market_bar(184.1, 190.0))
    assert not calls
    Strategy.on_bar(stub, _market_bar(184.0, 190.0))
    assert calls[:2] == [("cancel",), ("close", True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(99.5, 100.0))
    assert ("close", True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, state = _bar_stub(pending=True)
    stub._exit_pending = True
    stub.previous_close = 101.0
    stub.below_count = 3
    Strategy.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    state["pending"] = False
    Strategy.on_bar(stub, _market_bar(98.0, 99.0))
    assert stub._exit_pending is False and _entries(calls) == [("enter", 99.0)]


def test_higher_close_streak_exit_is_reduce_only():
    stub, calls, _ = _bar_stub(long=True)
    stub.previous_close = 100.0
    stub.above_count = 2
    Strategy.on_bar(stub, _market_bar(99.0, 101.0))
    assert calls == [("close", True)]
