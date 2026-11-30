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

import strategies.simple_momentum_sma_ema_volume.strategy as strategy_module
from strategies.simple_momentum_sma_ema_volume.strategy import SimpleMomentumSmaEmaVolume, SimpleMomentumSmaEmaVolumeConfig

PACKAGE = Path(__file__).resolve().parents[1]

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.simple_momentum_sma_ema_volume import SimpleMomentumSmaEmaVolume
from strategies.simple_momentum_sma_ema_volume import SimpleMomentumSmaEmaVolumeConfig
from strategies.simple_momentum_sma_ema_volume.strategy import _BarValues
from strategies.simple_momentum_sma_ema_volume.strategy import _MovingAverages
from strategies.simple_momentum_sma_ema_volume.strategy import _crossed_under
from strategies.simple_momentum_sma_ema_volume.strategy import _entry_signal


class SimpleMomentumSmaEmaVolumeTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = SimpleMomentumSmaEmaVolumeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
            ),
            sma_length=10,
            ema_length=20,
            volume_trigger=10,
        )
        strategy = SimpleMomentumSmaEmaVolume(config)

        self.assertEqual(strategy.config.sma_length, 10)
        self.assertEqual(strategy.config.ema_length, 20)
        self.assertEqual(strategy.config.volume_trigger, 10)

    def test_each_source_entry_pattern_is_preserved(self) -> None:
        three_up = (
            _BarValues(20.0, 9.0, 10.0, 0.0),
            _BarValues(15.0, 10.0, 11.0, 10.0),
            _BarValues(12.0, 11.0, 12.0, 0.0),
            _BarValues(13.0, 12.0, 13.0, 0.0),
        )
        aggressive_three = (
            _BarValues(20.0, 19.0, 20.0, 0.0),
            _BarValues(10.0, 9.0, 10.0, 0.0),
            _BarValues(11.0, 10.0, 10.5, 0.0),
            _BarValues(12.0, 11.0, 11.0, 0.0),
        )
        aggressive_four = (
            _BarValues(10.0, 9.0, 10.0, 0.0),
            _BarValues(20.0, 19.0, 9.0, 0.0),
            _BarValues(11.0, 10.0, 9.0, 0.0),
            _BarValues(12.0, 11.0, 11.0, 0.0),
        )

        self.assertTrue(_entry_signal(11.0, 10.0, three_up, 10))
        self.assertTrue(_entry_signal(11.0, 10.0, aggressive_three, 10))
        self.assertTrue(_entry_signal(11.0, 10.0, aggressive_four, 10))
        self.assertFalse(_entry_signal(10.0, 11.0, three_up, 10))

    def test_exit_requires_downward_cross(self) -> None:
        self.assertTrue(_crossed_under(11.0, 10.0, 9.0, 10.0))
        self.assertFalse(_crossed_under(9.0, 10.0, 8.0, 10.0))
        self.assertFalse(_crossed_under(9.0, 10.0, 11.0, 10.0))

    def test_moving_average_warmup_and_values(self) -> None:
        averages = _MovingAverages(sma_length=2, ema_length=3)
        self.assertEqual(averages.update(1.0), (None, None))
        self.assertEqual(averages.update(2.0), (1.5, None))
        self.assertEqual(averages.update(3.0), (2.5, 2.0))
        self.assertEqual(averages.update(4.0), (3.5, 3.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = SimpleMomentumSmaEmaVolumeConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            sma_length=values["sma_length"],
            ema_length=values["ema_length"],
            volume_trigger=values["volume_trigger"],
            warmup_days=values["warmup_days"],
        )

        self.assertGreater(config.sma_length, 0)
        self.assertGreater(config.ema_length, 0)
        self.assertGreater(config.volume_trigger, 0)
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))
        self.assertFalse(preset["backtest"]["download"])

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("simple_momentum_sma_ema_volume", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, SimpleMomentumSmaEmaVolumeConfig)
        self.assertIs(descriptor.strategy_cls, SimpleMomentumSmaEmaVolume)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.simple_momentum_sma_ema_volume as package

        exported = [getattr(package, name) for name in package.__all__]
        config_types = [
            value
            for value in exported
            if isinstance(value, type) and issubclass(value, StrategyConfig)
        ]
        strategy_types = [
            value
            for value in exported
            if isinstance(value, type) and issubclass(value, Strategy)
        ]
        self.assertEqual(config_types, [SimpleMomentumSmaEmaVolumeConfig])
        self.assertEqual(strategy_types, [SimpleMomentumSmaEmaVolume])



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
        result = SimpleMomentumSmaEmaVolume._qty(stub, 100.0)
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
    return SimpleMomentumSmaEmaVolumeConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = SimpleMomentumSmaEmaVolume(_config())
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
        setattr(stub, name, MethodType(getattr(SimpleMomentumSmaEmaVolume, name), stub))
    _prepare(stub, signal)
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_long_loss_exit_uses_actual_average_entry_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=AVG)
    with _signal_ctx("none"):
        SimpleMomentumSmaEmaVolume.on_bar(stub, BARS(AVG)["long_ok"])
    assert ("cancel", INSTRUMENT) not in calls and stub._exit_pending is False
    stub, calls, _ = _bar_stub(long=True, avg_px_open=AVG, signal="short")
    with _signal_ctx("short"):
        SimpleMomentumSmaEmaVolume.on_bar(stub, BARS(AVG)["long_hit"])
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_restart_rebuilds_loss_exit_from_cache_position():
    # After a restart only the cache position exists; the exit is derived from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=2 * AVG)
    with _signal_ctx("none"):
        SimpleMomentumSmaEmaVolume.on_bar(stub, BARS(2 * AVG)["long_hit"])
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    with _signal_ctx("none"):
        SimpleMomentumSmaEmaVolume.on_bar(stub, BARS(AVG)["normal"])
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signal="long")
    stub._exit_pending = True
    with _signal_ctx("long"):
        SimpleMomentumSmaEmaVolume.on_bar(stub, BARS(AVG)["normal"])
    assert stub._exit_pending is True and not _entries(calls)
    assert ("cancel", INSTRUMENT) in calls
    state["pending"] = False
    stub, calls, state = _bar_stub(signal="long")
    stub._exit_pending = True
    with _signal_ctx("long"):
        SimpleMomentumSmaEmaVolume.on_bar(stub, BARS(AVG)["normal"])
    assert stub._exit_pending is False
    assert [c[1] for c in _entries(calls)] == [OrderSide.BUY]


def test_flat_long_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signal="long")
    with _signal_ctx("long"):
        SimpleMomentumSmaEmaVolume.on_bar(stub, BARS(AVG)["normal"])
    assert [c[1] for c in _entries(calls)] == [OrderSide.BUY]
    assert not [c for c in calls if c[0] == "close"]

TICK = 0.01
AVG = 100.0
BARS = _pct_bars(5.0)
BIND = ["_stop_hit", "_latch_exit"]


def _prepare(stub, signal):
    from collections import deque
    current = (1.0, 2.0) if signal == "short" else (2.0, 1.0)
    stub._averages = SimpleNamespace(update=lambda close: current)
    stub._previous_sma, stub._previous_ema = 2.0, 1.0
    stub._prior_bars = deque(maxlen=4)
    stub._bar_values = SimpleMomentumSmaEmaVolume._bar_values


def _signal_ctx(kind):
    return patch.object(strategy_module, "_entry_signal", return_value=kind == "long")


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        SimpleMomentumSmaEmaVolume(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
