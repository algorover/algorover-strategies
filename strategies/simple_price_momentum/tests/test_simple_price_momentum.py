import ast
import contextlib
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

import strategies.simple_price_momentum.strategy as strategy_module
from strategies.simple_price_momentum.strategy import SimplePriceMomentum, SimplePriceMomentumConfig

PACKAGE = Path(__file__).resolve().parents[1]

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.simple_price_momentum import SimplePriceMomentum
from strategies.simple_price_momentum import SimplePriceMomentumConfig
from strategies.simple_price_momentum.strategy import _exit_offsets
from strategies.simple_price_momentum.strategy import _PriceMomentumState
from strategies.simple_price_momentum.strategy import _swma


class SimplePriceMomentumTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = SimplePriceMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            consecutive_orders=False,
            stop_loss_ticks=250,
            reward_risk=10,
            warmup_days=1,
        )
        strategy = SimplePriceMomentum(config)
        self.assertFalse(strategy.config.consecutive_orders)
        self.assertEqual(strategy.config.stop_loss_ticks, 250)
        self.assertEqual(strategy.config.reward_risk, 10)
        self.assertEqual(strategy.config.order_fraction, 1.0)

    def test_swma_uses_pine_fixed_weights(self):
        from collections import deque

        self.assertIsNone(_swma(deque([1.0, 2.0, 3.0], maxlen=4)))
        self.assertAlmostEqual(
            _swma(deque([1.0, 2.0, 4.0, 8.0], maxlen=4)),
            21.0 / 6.0,
        )

    def test_signal_requires_vwap_trigger_then_swma_confirmation(self):
        state = _PriceMomentumState(consecutive_orders=False)
        closes = [1.0, 1.0, 4.0, 1.0, 2.0, 3.0]
        signals = [
            state.update(close, 1.0, "2026-08-18")
            for close in closes
        ]
        self.assertEqual(signals, [False, False, False, False, False, True])

    def test_non_consecutive_mode_emits_only_first_true_bar(self):
        state = _PriceMomentumState(consecutive_orders=False)
        closes = [1.0, 1.0, 4.0, 1.0, 2.0, 3.0, 4.0]
        signals = [state.update(close, 1.0, "2026-08-18") for close in closes]
        self.assertEqual(signals[-2:], [True, False])

    def test_session_vwap_resets_on_new_utc_day(self):
        state = _PriceMomentumState(consecutive_orders=False)
        for close in [10.0, 9.0, 8.0, 7.0]:
            state.update(close, 1.0, "2026-08-17")
        self.assertFalse(state.update(20.0, 1.0, "2026-08-18"))

    def test_exit_offsets_preserve_effective_pine_arguments(self):
        take_profit_ticks, stop_loss_ticks = _exit_offsets(250, 10)
        self.assertEqual(take_profit_ticks, 250)
        self.assertEqual(stop_loss_ticks, 2500)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = SimplePriceMomentumConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            consecutive_orders=strategy_data["consecutive_orders"],
            stop_loss_ticks=strategy_data["stop_loss_ticks"],
            reward_risk=strategy_data["reward_risk"],
            order_fraction=strategy_data["order_fraction"],
            initial_capital=strategy_data["initial_capital"],
            warmup_days=strategy_data["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, 1)
        self.assertLessEqual(config.order_fraction, 1.0)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy("simple_price_momentum", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, SimplePriceMomentum)
        self.assertIs(descriptor.config_cls, SimplePriceMomentumConfig)



# --- Strategy Refactor V3 contract -------------------------------------------------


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
        result = SimplePriceMomentum._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    return SimplePriceMomentumConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = SimplePriceMomentum(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _pct_bars(p):
    def bars(avg):
        lo = avg * (100.0 - p) / 100.0
        hi = avg * (100.0 + p) / 100.0
        return {
            "normal": _market_bar(avg * 1.01, avg * 0.99, avg * 1.005),
            "long_ok": _market_bar(avg * 1.01, lo + 0.01, avg),
            "long_hit": _market_bar(avg * 1.01, lo, avg),
            "short_ok": _market_bar(hi - 0.01, avg * 0.99, avg),
            "short_hit": _market_bar(hi, avg * 0.99, avg),
        }
    return bars


# --- V3 exit, latch and flip behaviour --------------------------------------------------------

INSTRUMENT = InstrumentId.from_str(_preset()["strategy"]["instrument_id"])
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])


def _num(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return SimpleNamespace(bar_type=BAR, high=_num(high), low=_num(low), close=_num(close),
                           open=_num(close if open_ is None else open_), volume=_num(100.0), ts_event=0)


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None, signal="none"):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions, "pending": pending}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "bar_type": BAR}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=SimpleNamespace(price_increment=_num(TICK)),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"], _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        _enter_long=lambda price: calls.append(("enter", OrderSide.BUY, price)),
        _qty=lambda price: 1.0,
        submit_order=lambda order: calls.append(("enter", order["order_side"], None)),
    )
    for name in BIND:
        setattr(stub, name, MethodType(getattr(SimplePriceMomentum, name), stub))
    _prepare(stub, signal)
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_long_loss_exit_uses_actual_average_entry_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=AVG)
    with _signal_ctx("none"):
        SimplePriceMomentum.on_bar(stub, BARS(AVG)["long_ok"])
    assert ("cancel", INSTRUMENT) not in calls and stub._exit_pending is False
    stub, calls, _ = _bar_stub(long=True, avg_px_open=AVG, signal="short")
    with _signal_ctx("short"):
        SimplePriceMomentum.on_bar(stub, BARS(AVG)["long_hit"])
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_restart_rebuilds_loss_exit_from_cache_position():
    # After a restart only the cache position exists; the exit is derived from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=2 * AVG)
    with _signal_ctx("none"):
        SimplePriceMomentum.on_bar(stub, BARS(2 * AVG)["long_hit"])
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    with _signal_ctx("none"):
        SimplePriceMomentum.on_bar(stub, BARS(AVG)["normal"])
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signal="long")
    stub._exit_pending = True
    with _signal_ctx("long"):
        SimplePriceMomentum.on_bar(stub, BARS(AVG)["normal"])
    assert stub._exit_pending is True and not _entries(calls)
    assert ("cancel", INSTRUMENT) in calls
    state["pending"] = False
    stub, calls, state = _bar_stub(signal="long")
    stub._exit_pending = True
    with _signal_ctx("long"):
        SimplePriceMomentum.on_bar(stub, BARS(AVG)["normal"])
    assert stub._exit_pending is False
    assert [c[1] for c in _entries(calls)] == [OrderSide.BUY]


def test_flat_long_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signal="long")
    with _signal_ctx("long"):
        SimplePriceMomentum.on_bar(stub, BARS(AVG)["normal"])
    assert [c[1] for c in _entries(calls)] == [OrderSide.BUY]
    assert not [c for c in calls if c[0] == "close"]

TICK = 0.25
AVG = 1000.0
BIND = ["_exit_hit", "_exit_prices", "_latch_exit"]


def BARS(avg):
    # Preset: effective take-profit 150 ticks, stop 150 x 5 = 750 ticks (tick 0.25 in the stub).
    return {
        "normal": _market_bar(avg + 10.0, avg - 10.0, avg + 5.0),
        "long_ok": _market_bar(avg + 10.0, avg - 187.25, avg),
        "long_hit": _market_bar(avg + 10.0, avg - 187.5, avg),
    }


def _prepare(stub, signal):
    stub._advance = lambda bar, emit_signal: signal == "long"


def _signal_ctx(kind):
    return contextlib.nullcontext()


def test_take_profit_measured_from_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=AVG)
    SimplePriceMomentum.on_bar(stub, _market_bar(AVG + 37.25, AVG - 10.0, AVG))
    assert calls == []
    SimplePriceMomentum.on_bar(stub, _market_bar(AVG + 37.5, AVG - 10.0, AVG))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        SimplePriceMomentum(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
