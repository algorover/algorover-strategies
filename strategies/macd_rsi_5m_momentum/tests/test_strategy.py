import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy
from strategies.macd_rsi_5m_momentum import MacdRsi5mMomentum, MacdRsi5mMomentumConfig
from strategies.macd_rsi_5m_momentum.strategy import _cross_signals, _source_close_condition


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1.0:.2f}"),
        low=Price.from_str(f"{close - 1.0:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = MacdRsi5mMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            rsi_length=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            macd_short_length=12,
            macd_long_length=26,
            macd_signal_length=9,
            stop_loss_pct=1.0,
            take_profit_pct=2.0,
        )
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.macd_long_length, 26)
        self.assertEqual(config.stop_loss_pct, 1.0)
        self.assertEqual(config.take_profit_pct, 2.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        descriptor = resolve_strategy(
            "macd_rsi_5m_momentum", strategies_root=Path(__file__).resolve().parents[2]
        )
        config = instantiate_config_class(descriptor.config_cls, payload["strategy"])
        self.assertIsInstance(config, MacdRsi5mMomentumConfig)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLess(config.macd_short_length, config.macd_long_length)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertGreaterEqual(config.warmup_days * 12, config.macd_long_length + config.macd_signal_length)

    def test_package_exposes_one_discoverable_pair(self) -> None:
        descriptor = resolve_strategy(
            "macd_rsi_5m_momentum", strategies_root=Path(__file__).resolve().parents[2]
        )
        self.assertIs(descriptor.strategy_cls, MacdRsi5mMomentum)
        self.assertIs(descriptor.config_cls, MacdRsi5mMomentumConfig)

    def test_combined_long_and_disjunctive_short_signals(self) -> None:
        long_signal, short_signal = _cross_signals(
            previous_rsi=29.0,
            rsi=31.0,
            previous_macd=-2.0,
            macd=1.0,
            previous_signal=-1.0,
            signal=0.0,
            oversold=30.0,
            overbought=70.0,
        )
        self.assertTrue(long_signal)
        self.assertFalse(short_signal)

        long_signal, short_signal = _cross_signals(
            previous_rsi=71.0,
            rsi=69.0,
            previous_macd=2.0,
            macd=3.0,
            previous_signal=1.0,
            signal=2.0,
            oversold=30.0,
            overbought=70.0,
        )
        self.assertFalse(long_signal)
        self.assertTrue(short_signal)

    def test_source_current_close_exit_asymmetry_is_preserved(self) -> None:
        self.assertFalse(_source_close_condition(long=True, close=100.0, stop_pct=1.0, take_pct=2.0))
        self.assertTrue(_source_close_condition(long=False, close=100.0, stop_pct=1.0, take_pct=2.0))

    def test_compiled_indicators_accept_the_numeric_update_path(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
        strategy = MacdRsi5mMomentum(
            MacdRsi5mMomentumConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=bar_type,
            ),
        )
        for index in range(60):
            close = 100.0 + index * 0.5 + (2.0 if index % 7 == 0 else 0.0)
            long_signal, short_signal = strategy._advance(_bar(bar_type, close, index))
            self.assertIsInstance(long_signal, bool)
            self.assertIsInstance(short_signal, bool)

    def test_invalid_threshold_order_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "rsi_oversold"):
            MacdRsi5mMomentum(
                MacdRsi5mMomentumConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
                    rsi_overbought=30.0,
                    rsi_oversold=70.0,
                ),
            )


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

from strategies.macd_rsi_5m_momentum import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MacdRsi5mMomentum
CONFIG_CLS = strategy_module.MacdRsi5mMomentumConfig
SIZE_METHOD = "_quantity"
SLUG = "macd-rsi-5m-momentum"
LEGACY_NOTIONAL = 0.3
INVALID = [{"order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]
STOP_PCT = 1.0
STUB_CONFIG = {"stop_loss_pct": 1.0, "take_profit_pct": 2.0}
SHORT_STOP_TEST = False
BOUND = ["_stop_hit", "_latch_exit", "_is_flat", "_flip"]
STUB_EXTRA = dict


def SIG(kind):
    return (kind == "long", kind == "short")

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


# --- Reversal / loss-exit behaviour (stubbed engine) ---------------------------------
# Requires module globals: Strategy, SIG (callable: "long" | "short" | "none" -> signals),
# STOP_PCT, STUB_CONFIG, BOUND (strategy methods bound onto the stub), STUB_EXTRA
# (callable -> extra stub attributes), SHORT_STOP_TEST (bool).

INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])


def _market_bar(high, low, close, ts=0):
    return SimpleNamespace(bar_type=BAR, ts_event=ts,
                           open=SimpleNamespace(as_double=lambda: close),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           volume=SimpleNamespace(as_double=lambda: 1.0))


def _bar_stub(*, long=False, short=False, pending=False, signals=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, **STUB_CONFIG),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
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


def test_flat_signal_enters_directly():
    stub, calls, _ = _bar_stub(signals=SIG("long"))
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.2))
    assert calls == [("enter", OrderSide.BUY, 100.2)]
    stub, calls, _ = _bar_stub(signals=SIG("short"))
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.2))
    assert calls == [("enter", OrderSide.SELL, 100.2)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=SIG("long"), avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.2))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.2)
    state["positions"], state["short"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.2)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=SIG("short"))
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.2))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub2, calls2, state2 = _bar_stub(long=True, signals=SIG("short"))
    Strategy.on_bar(stub2, _market_bar(100.5, 99.9, 100.2))
    state2["positions"], state2["long"] = [], False
    stub2._has_pending = lambda: True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls2)


def test_long_stop_uses_actual_average_entry_and_latches_without_entry():
    level = 100.0 * (100.0 - STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(long=True, signals=SIG("short"), avg_px_open=100.0)
    stub._advance = lambda *a, **k: SIG("none")
    Strategy.on_bar(stub, _market_bar(100.5, level + 0.01, level + 0.5))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    stub, calls, _ = _bar_stub(long=True, signals=SIG("short"), avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.5, level, level + 0.5))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not _entries(calls)
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    if not SHORT_STOP_TEST:
        pytest.skip("source closes shorts on the next bar; covered by a dedicated test")
    level = 100.0 * (100.0 + STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(level - 0.01, 99.9, 100.0))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    Strategy.on_bar(stub, _market_bar(level, 99.9, 100.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    # After a restart the stop is rebuilt from the cached avg_px_open; a net position
    # without a usable strategy position record cannot be protected and is closed.
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _bar_stub(short=True, avg_px_open=0.0)
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, _ = _bar_stub(pending=True, signals=SIG("long"))
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    assert ("cancel", INSTRUMENT) in calls
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert stub._exit_pending is False
    assert _entries(calls)[-1][1] == OrderSide.BUY


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(long=True, signals=SIG("long"))
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert not _entries(calls) and not [c for c in calls if c[0] == "close"]


def test_pending_order_blocks_new_entry():
    stub, calls, _ = _bar_stub(pending=True, signals=SIG("long"))
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert not calls


def test_source_expression_closes_short_on_next_bar_through_latch():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.5, 99.9, 100.0))
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and not _entries(calls)
