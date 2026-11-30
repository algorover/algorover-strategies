import json
import re
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_breakout_volatility_channel import DualBreakoutVolatilityChannel
from strategies.dual_breakout_volatility_channel import DualBreakoutVolatilityChannelConfig
from strategies.dual_breakout_volatility_channel.strategy import breakout_signal


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualBreakoutVolatilityChannelConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ribbon_period=46,
            keltner_length=81,
            keltner_multiplier=2.5,
            use_true_range=True,
            di_length=19,
            dmi_benchmark=27.0,
            take_profit_1_pct=4.5,
            take_profit_1_fraction=0.15,
            take_profit_2_pct=20.0,
            stop_loss_pct=4.0,
            order_fraction=1.0,
            warmup_days=5,
        )
        strategy = DualBreakoutVolatilityChannel(config)
        self.assertEqual(strategy.config.keltner_length, 81)
        self.assertEqual(strategy.config.order_fraction, 1.0)

    def test_signal_preserves_direction_and_trend_gate(self) -> None:
        raw, long_entry = breakout_signal(
            open_price=100.0,
            close=112.0,
            lower=90.0,
            upper=110.0,
            ema=105.0,
            sma=103.0,
            plus_di=31.0,
            minus_di=18.0,
            benchmark=27.0,
        )
        self.assertTrue(raw)
        self.assertTrue(long_entry)
        raw, long_entry = breakout_signal(
            open_price=100.0,
            close=112.0,
            lower=90.0,
            upper=110.0,
            ema=102.0,
            sma=103.0,
            plus_di=31.0,
            minus_di=18.0,
            benchmark=27.0,
        )
        self.assertTrue(raw)
        self.assertFalse(long_entry)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_data = payload["strategy"]
        config = DualBreakoutVolatilityChannelConfig(
            **strategy_data,
        )
        self.assertEqual(config.instrument_id, payload["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), payload["backtest"]["markets"][0]["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_marketplace_version_and_timeframe(self) -> None:
        manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        version = tuple(int(part) for part in manifest["version"].split("."))
        self.assertGreaterEqual(version, (0, 0, 2))
        self.assertEqual(manifest["markets"]["timeframes"], ["1-hour"])

    def test_local_discovery(self) -> None:
        resolved = resolve_strategy(
            "dual_breakout_volatility_channel", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, DualBreakoutVolatilityChannel)
        self.assertIs(resolved.config_cls, DualBreakoutVolatilityChannelConfig)

    def test_python_sources_are_english_only(self) -> None:
        chinese = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
        for path in PACKAGE_ROOT.rglob("*.py"):
            self.assertIsNone(chinese.search(path.read_text()), str(path))


import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.dual_breakout_volatility_channel import strategy as strategy_module
from strategies.dual_breakout_volatility_channel.strategy import DualBreakoutVolatilityChannel, DualBreakoutVolatilityChannelConfig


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
        result = DualBreakoutVolatilityChannel._quantity(stub, 100.0)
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
    return DualBreakoutVolatilityChannelConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualBreakoutVolatilityChannel(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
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


def _state(*, raw=False, entry=False, lower=90.0, upper=110.0):
    return SimpleNamespace(lower=lower, upper=upper, raw_breakout=raw, entry_long=entry)


def _bar_stub(*, long=False, pending=False, state=None, avg_px_open=100.0, open_positions=None,
              stop=0.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    holder = {"positions": positions if open_positions is None else open_positions, "long": long}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=4.0, take_profit_1_fraction=0.15),
        portfolio=SimpleNamespace(is_net_long=lambda i: holder["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        _exit_pending=False, _signal_stop_price=stop, _tp1_price=0.0, _tp2_price=0.0,
        _tp1_done=False,
        _advance=lambda bar: state,
        _refresh_take_profit_prices=lambda: None,
        _partial_close=lambda fraction: calls.append(("partial", fraction)),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_breached", "_latch_exit", "_reset_position_state"):
        setattr(stub, name, MethodType(getattr(DualBreakoutVolatilityChannel, name), stub))
    return stub, calls, holder


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_signal_stop_latches_reduce_only_close_until_flat():
    stub, calls, holder = _bar_stub(long=True, state=_state(entry=True), stop=96.0)
    DualBreakoutVolatilityChannel.on_bar(stub, _market_bar(100.0, 95.9, 97.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._signal_stop_price == 0.0
    holder.update(long=False, positions=[])
    stub._has_pending = lambda: True
    DualBreakoutVolatilityChannel.on_bar(stub, _market_bar(100.0, 95.0, 97.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    DualBreakoutVolatilityChannel.on_bar(stub, _market_bar(100.0, 95.0, 97.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 97.0)


def test_unknown_signal_stop_falls_back_to_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, state=_state(), avg_px_open=100.0)
    DualBreakoutVolatilityChannel.on_bar(stub, _market_bar(101.0, 96.01, 97.0))
    assert calls == []
    DualBreakoutVolatilityChannel.on_bar(stub, _market_bar(101.0, 96.0, 97.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_fallback_stop_runs_during_indicator_warmup():
    stub, calls, _ = _bar_stub(long=True, state=None, avg_px_open=100.0)
    DualBreakoutVolatilityChannel.on_bar(stub, _market_bar(101.0, 96.0, 97.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[], state=_state())
    DualBreakoutVolatilityChannel.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_partial_take_profit_is_reduce_only_fraction_and_no_add():
    stub, calls, _ = _bar_stub(long=True, state=_state(entry=True), stop=90.0)
    stub._tp1_price = 104.5
    DualBreakoutVolatilityChannel.on_bar(stub, _market_bar(105.0, 99.0, 104.0))
    assert calls == [("partial", 0.15)]
    assert not [c for c in calls if c[0] == "enter"]


def test_lower_band_exit_latches():
    stub, calls, _ = _bar_stub(long=True, state=_state(lower=99.0), stop=90.0)
    DualBreakoutVolatilityChannel.on_bar(stub, _market_bar(101.0, 97.0, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"take_profit_1_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualBreakoutVolatilityChannel(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
