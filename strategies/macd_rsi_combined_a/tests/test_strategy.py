import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.macd_rsi_combined_a import MacdRsiCombinedA, MacdRsiCombinedAConfig
from strategies.macd_rsi_combined_a.strategy import _macd_rsi_signal


class MacdRsiCombinedATests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = MacdRsiCombinedAConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            macd_fast_length=5,
            macd_slow_length=35,
            macd_signal_smoothing=5,
            rsi_length=14,
        )

        self.assertEqual(config.macd_fast_length, 5)
        self.assertEqual(config.macd_slow_length, 35)
        self.assertEqual(config.macd_signal_smoothing, 5)
        self.assertEqual(config.rsi_length, 14)

    def test_signal_preserves_long_only_entry_and_exit_rules(self) -> None:
        self.assertEqual(_macd_rsi_signal(-1.0, 0.0, 1.0, 0.0, 39.9), (True, False))
        self.assertEqual(_macd_rsi_signal(1.0, 0.0, -1.0, 0.0, 60.1), (False, True))
        self.assertEqual(_macd_rsi_signal(-1.0, 0.0, 1.0, 0.0, 40.0), (False, False))
        self.assertEqual(_macd_rsi_signal(1.0, 0.0, -1.0, 0.0, 60.0), (False, False))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = MacdRsiCombinedAConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            macd_fast_length=strategy_values["macd_fast_length"],
            macd_slow_length=strategy_values["macd_slow_length"],
            macd_signal_smoothing=strategy_values["macd_signal_smoothing"],
            rsi_length=strategy_values["rsi_length"],
            warmup_days=strategy_values["warmup_days"],
        )

        self.assertEqual(config.instrument_id.value, preset["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), preset["backtest"]["markets"][0]["bar_type"])
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        self.assertGreater(config.warmup_days, 0)

    def test_discovery_resolves_exported_classes(self) -> None:
        descriptor = resolve_strategy(
            "macd_rsi_combined_a", strategies_root=Path(__file__).resolve().parents[2]
        )
        self.assertIs(descriptor.strategy_cls, MacdRsiCombinedA)
        self.assertIs(descriptor.config_cls, MacdRsiCombinedAConfig)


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

from strategies.macd_rsi_combined_a import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MacdRsiCombinedA
CONFIG_CLS = strategy_module.MacdRsiCombinedAConfig
SIZE_METHOD = "_quantity"
SLUG = "macd-rsi-combined-a"
LEGACY_NOTIONAL = 0.1
INVALID = [{"order_fraction": 0.2}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]
STOP_PCT = 5.0
STUB_CONFIG = {"stop_loss_pct": 5.0}
STUB_EXTRA = dict


def SIG(kind):
    return (kind == "buy", kind == "exit")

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


# --- Long-only exit / latch behaviour (stubbed engine) -------------------------------
# Requires module globals: Strategy, SIG (callable: "buy" | "exit" | "none" -> signals),
# STOP_PCT, STUB_CONFIG, STUB_EXTRA (callable -> extra stub attributes).

INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_stop_hit", "_latch_exit", "_is_flat"]


def _market_bar(high, low, close, ts=0):
    return SimpleNamespace(bar_type=BAR, ts_event=ts,
                           open=SimpleNamespace(as_double=lambda: close),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           volume=SimpleNamespace(as_double=lambda: 1.0))


def _bar_stub(*, long=False, pending=False, signals=None, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions, "long": long}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, **STUB_CONFIG),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda *a, **k: SIG("none") if signals is None else signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        **STUB_EXTRA(),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_buy_signal_enters_long():
    stub, calls, _ = _bar_stub(signals=SIG("buy"))
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.5))
    assert calls == [("enter", OrderSide.BUY, 100.5)]


def test_signal_exit_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, signals=SIG("exit"))
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and not _entries(calls)


def test_stop_uses_actual_average_entry_and_latches_without_entry():
    level = 100.0 * (100.0 - STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(long=True, signals=SIG("buy"), avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.5, level + 0.01, level + 0.5))
    assert not calls
    stub, calls, _ = _bar_stub(long=True, signals=SIG("buy"), avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.5, level, level + 0.5))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not _entries(calls) and stub._exit_pending is True


def test_restart_position_without_strategy_record_is_closed_via_latch():
    # After a restart the stop is rebuilt from the cached avg_px_open every bar; a net
    # position without a usable strategy position record cannot be protected and is closed.
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _bar_stub(long=True, avg_px_open=0.0)
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending_then_signal_may_reenter():
    stub, calls, _ = _bar_stub(pending=True, signals=SIG("buy"))
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    assert ("cancel", INSTRUMENT) in calls
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert stub._exit_pending is False
    assert _entries(calls)[-1][1] == OrderSide.BUY


def test_open_long_never_adds_and_pending_blocks_entry():
    stub, calls, _ = _bar_stub(long=True, signals=SIG("buy"))
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert not _entries(calls)
    stub, calls, _ = _bar_stub(pending=True, signals=SIG("buy"))
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert not calls
