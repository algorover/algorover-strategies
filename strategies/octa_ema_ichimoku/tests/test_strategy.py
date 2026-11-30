from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.octa_ema_ichimoku import __all__
from strategies.octa_ema_ichimoku.strategy import OctaEmaIchimokuStrategy
from strategies.octa_ema_ichimoku.strategy import OctaEmaIchimokuStrategyConfig
from strategies.octa_ema_ichimoku.strategy import octa_ema_ichimoku_signal


class OctaEmaIchimokuSignalTests(unittest.TestCase):
    def test_source_defaults_are_representable_by_explicit_config(self) -> None:
        config = OctaEmaIchimokuStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            ema_1_period=5,
            ema_2_period=11,
            ema_3_period=15,
            ema_4_period=18,
            ema_5_period=21,
            ema_6_period=24,
            ema_7_period=28,
            ema_8_period=34,
            conversion_period=9,
            base_period=26,
            span_a_period=52,
            displacement=26,
            warmup_days=90,
        )
        self.assertEqual(config.ema_2_period, 11)
        self.assertEqual(config.ema_8_period, 34)
        self.assertEqual(config.span_a_period, 52)

    def test_long_entry_requires_bullish_ribbon_above_both_cloud_values(self) -> None:
        closes = [100.0] * 78 + [110.0] * 40
        highs = [101.0] * len(closes)
        lows = [99.0] * len(closes)
        self.assertEqual(
            octa_ema_ichimoku_signal(
                highs=highs,
                lows=lows,
                closes=closes,
                ema_2_period=11,
                ema_8_period=34,
                conversion_period=9,
                base_period=26,
                span_a_period=52,
                displacement=26,
            ),
            "ENTER_LONG",
        )
        highs[-78:-26] = [140.0] * 52
        self.assertIsNone(
            octa_ema_ichimoku_signal(
                highs=highs,
                lows=lows,
                closes=closes,
                ema_2_period=11,
                ema_8_period=34,
                conversion_period=9,
                base_period=26,
                span_a_period=52,
                displacement=26,
            ),
        )

    def test_bearish_ribbon_exits_without_cloud_filter(self) -> None:
        closes = [110.0] * 80 + [90.0] * 40
        highs = [1000.0] * len(closes)
        lows = [1.0] * len(closes)
        self.assertEqual(
            octa_ema_ichimoku_signal(
                highs=highs,
                lows=lows,
                closes=closes,
                ema_2_period=11,
                ema_8_period=34,
                conversion_period=9,
                base_period=26,
                span_a_period=52,
                displacement=26,
            ),
            "EXIT_LONG",
        )

    def test_cloud_signal_waits_for_displaced_long_window(self) -> None:
        closes = [100.0] * 77
        closes[-1] = 110.0
        self.assertIsNone(
            octa_ema_ichimoku_signal(
                highs=[101.0] * len(closes),
                lows=[99.0] * len(closes),
                closes=closes,
                ema_2_period=11,
                ema_8_period=34,
                conversion_period=9,
                base_period=26,
                span_a_period=52,
                displacement=26,
            ),
        )


class OctaEmaIchimokuPackageTests(unittest.TestCase):
    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        config = OctaEmaIchimokuStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(payload["backtest"]["days"], 90)
        self.assertFalse(payload["backtest"]["download"])

    def test_package_exports_exactly_one_config_and_one_strategy(self) -> None:
        exported = [OctaEmaIchimokuStrategy, OctaEmaIchimokuStrategyConfig]
        self.assertEqual(
            __all__,
            ["OctaEmaIchimokuStrategy", "OctaEmaIchimokuStrategyConfig"],
        )
        self.assertEqual(
            sum(
                isinstance(item, type)
                and issubclass(item, StrategyConfig)
                and item is not StrategyConfig
                for item in exported
            ),
            1,
        )
        self.assertEqual(
            sum(
                isinstance(item, type)
                and issubclass(item, Strategy)
                and item is not Strategy
                for item in exported
            ),
            1,
        )

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("octa_ema_ichimoku", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, OctaEmaIchimokuStrategy)
        self.assertIs(resolved.config_cls, OctaEmaIchimokuStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.octa_ema_ichimoku import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.OctaEmaIchimokuStrategy
SLUG = "octa-ema-ichimoku"
V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = CLS._qty(stub, 100.0)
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
    cfg = _preset()["strategy"]
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return strategy_module.OctaEmaIchimokuStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.001},
    {'stop_loss_pct': 100.0},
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
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




OTHER_BAR = BarType.from_str(V3_INSTRUMENT + "-12-HOUR-LAST-EXTERNAL")
BOUND = ("_stop_hit", "_latch_exit", "_is_flat", "_strategy_entry", "_bracket_hit", "_restore_brackets", "_restore_bracket", "_restore_take_profit", "_restore_stops", "_bracket_levels",
         "_manage_brackets", "_manage_exits", "_arm_brackets", "_arm_bracket", "_arm_entry", "_clear_brackets",
         "_clear_bracket", "_reset_position_state", "_open", "_risk_exit", "_partial_close")


def _v3stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None, **attrs):
    calls = []
    positions = ([SimpleNamespace(avg_px_open=avg_px_open, quantity=10.0, is_long=long)]
                 if (long or short) else [])
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    cfg = {**_preset()["strategy"], "instrument_id": V3_INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR,
        instrument=SimpleNamespace(make_qty=lambda raw, round_down=True: raw),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
    )
    stub._enter = lambda side, price: calls.append(("enter", side, price))
    for name in BOUND:
        if hasattr(CLS, name):
            setattr(stub, name, MethodType(getattr(CLS, name), stub))
    for key, value in attrs.items():
        setattr(stub, key, value)
    return stub, calls, state


def _mbar(high, low, close, bar_type=None):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=bar_type or V3_BAR, high=value(high), low=value(low),
                           close=value(close), open=value(close), volume=value(1.0), ts_event=0)


def _closed():
    return SimpleNamespace(instrument_id=V3_INSTRUMENT)


LATCHED = [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


ENTER, EXIT, NONE = "ENTER_LONG", "EXIT_LONG", None
STOP_LOW = 90.0


def _lstub(signals=NONE, **kw):
    stub, calls, state = _v3stub(_bars=[], **kw)
    stub.config.bar_type = V3_BAR
    stub._enter_long = lambda price: calls.append(("enter", OrderSide.BUY, price))
    stub._signal = signals
    return stub, calls, state


def _run(stub, bar):
    with patch.object(strategy_module, "octa_ema_ichimoku_signal", return_value=stub._signal):
        CLS.on_bar(stub, bar)


def test_buy_signal_enters_long_when_flat():
    stub, calls, _ = _lstub(signals=ENTER)
    _run(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_signal_exit_closes_long_reduce_only():
    stub, calls, _ = _lstub(long=True, signals=EXIT)
    _run(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]


def test_stop_loss_boundary_from_actual_average_entry():
    stub, calls, _ = _lstub(long=True, signals=ENTER, avg_px_open=100.0)
    _run(stub, _mbar(101.0, STOP_LOW + 0.01, 98.0))
    assert calls == []
    _run(stub, _mbar(101.0, STOP_LOW, 98.0))
    assert calls == LATCHED and stub._exit_pending is True


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _lstub(long=True, open_positions=[])
    _run(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == LATCHED and stub._exit_pending is True


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _lstub(long=True, avg_px_open=200.0)
    _run(stub, _mbar(201.0, 2 * STOP_LOW + 0.01, 195.0))
    assert calls == []
    _run(stub, _mbar(201.0, 2 * STOP_LOW, 195.0))
    assert calls == LATCHED


def test_unexpected_short_is_closed_not_held():
    stub, calls, _ = _lstub(short=True, signals=ENTER)
    _run(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == LATCHED


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _lstub(pending=True, signals=ENTER)
    stub._exit_pending = True
    _run(stub, _mbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _mbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_held_long_does_not_add():
    stub, calls, _ = _lstub(long=True, signals=ENTER)
    _run(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
