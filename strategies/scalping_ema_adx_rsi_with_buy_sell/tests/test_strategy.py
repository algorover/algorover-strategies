from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.scalping_ema_adx_rsi_with_buy_sell.strategy import ScalpingEmaAdxRsiConfig
from strategies.scalping_ema_adx_rsi_with_buy_sell.strategy import SourceAdx
from strategies.scalping_ema_adx_rsi_with_buy_sell.strategy import SourceEma
from strategies.scalping_ema_adx_rsi_with_buy_sell.strategy import SourceRsi
from strategies.scalping_ema_adx_rsi_with_buy_sell.strategy import source_signal


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = ScalpingEmaAdxRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.ma_length, 50)
        self.assertEqual(config.rsi_length, 3)
        self.assertEqual(config.rsi_overbought, 80.0)
        self.assertEqual(config.rsi_oversold, 20.0)
        self.assertEqual(config.adx_smoothing, 5)
        self.assertEqual(config.di_length, 5)
        self.assertEqual(config.adx_limit, 30.0)
        self.assertTrue(config.enable_ema_rule)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = ScalpingEmaAdxRsiConfig(
            instrument_id=InstrumentId.from_str(strategy.pop("instrument_id")),
            bar_type=BarType.from_str(strategy.pop("bar_type")),
            **strategy,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertGreaterEqual(config.warmup_days * 288, config.ma_length)


class SourceIndicatorTest(unittest.TestCase):
    def test_ema_uses_first_value_seed(self) -> None:
        indicator = SourceEma(3)
        indicator.update(10.0)
        indicator.update(14.0)
        self.assertEqual(indicator.value, 12.0)

    def test_rsi_uses_source_length(self) -> None:
        indicator = SourceRsi(3)
        for close in (10.0, 11.0, 12.0, 11.0):
            indicator.update(close)
        self.assertTrue(indicator.initialized)
        self.assertAlmostEqual(indicator.value or 0.0, 200.0 / 3.0)

    def test_adx_uses_both_five_period_averages(self) -> None:
        indicator = SourceAdx(di_length=5, smoothing=5)
        for index in range(9):
            close = 100.0 + index
            indicator.update(close + 1.0, close - 1.0, close)
            self.assertFalse(indicator.initialized)
        indicator.update(110.0, 108.0, 109.0)
        self.assertTrue(indicator.initialized)
        self.assertAlmostEqual(indicator.value or 0.0, 100.0)


class SourceSignalTest(unittest.TestCase):
    def test_long_uses_recent_oversold_and_strict_confirmations(self) -> None:
        values = {
            "low": 101.0,
            "high": 104.0,
            "close": 103.0,
            "previous_high": 102.0,
            "previous_low": 99.0,
            "ema": 100.0,
            "recent_rsi": (19.0, 40.0, 50.0),
            "rsi_overbought": 80.0,
            "rsi_oversold": 20.0,
            "adx": 31.0,
            "adx_limit": 30.0,
            "enable_ema_rule": True,
        }
        self.assertEqual(source_signal(**values), 1)
        self.assertEqual(source_signal(**(values | {"low": 100.0})), 0)
        self.assertEqual(source_signal(**(values | {"adx": 30.0})), 0)
        self.assertEqual(source_signal(**(values | {"close": 102.0})), 0)

    def test_short_uses_recent_overbought_and_can_disable_ema(self) -> None:
        values = {
            "low": 96.0,
            "high": 99.0,
            "close": 97.0,
            "previous_high": 101.0,
            "previous_low": 98.0,
            "ema": 100.0,
            "recent_rsi": (60.0, 81.0, 50.0),
            "rsi_overbought": 80.0,
            "rsi_oversold": 20.0,
            "adx": 31.0,
            "adx_limit": 30.0,
            "enable_ema_rule": True,
        }
        self.assertEqual(source_signal(**values), -1)
        self.assertEqual(source_signal(**(values | {"high": 100.0})), 0)
        self.assertEqual(
            source_signal(**(values | {"high": 101.0, "enable_ema_rule": False})),
            -1,
        )



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.scalping_ema_adx_rsi_with_buy_sell import strategy as strategy_module  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.ScalpingEmaAdxRsiStrategy
CfgCls = strategy_module.ScalpingEmaAdxRsiConfig


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(initial_capital=1000000.0, leverage=1.0, max_equivalent_leverage=4.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=1000000.0, leverage=2.0, max_equivalent_leverage=4.0))
    _event(capsys)
    expected = 1000000.0 * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2.0 * expected, abs=0.01)
    assert float(two) > float(one)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "scalping-ema-adx-rsi-with-buy-sell"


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
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert 0 < strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_stop_loss_hit_uses_scaled_boundaries():
    hit = strategy_module.stop_loss_hit
    assert hit(1, 100.0, 101.0, 90.0, 10.0)
    assert not hit(1, 100.0, 101.0, 90.01, 10.0)
    assert hit(-1, 100.0, 110.0, 99.0, 10.0)
    assert not hit(-1, 100.0, 109.99, 99.0, 10.0)
    assert hit(1, None, 101.0, 99.0, 10.0)


def _flow_stub(*, side=0, pending=False, avg=100.0, positions=None):
    calls = []
    st = {"side": side, "pending": pending,
          "positions": ([SimpleNamespace(avg_px_open=avg)] if side else []) if positions is None else positions}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["side"] > 0,
                                  is_net_short=lambda i: st["side"] < 0),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _open=lambda target, price: calls.append(("enter", target, price)),
    )
    for name in ("_current_side", "_submit_target", "_latch_exit", "_stop_required"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _hl_bar(high, low):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, st = _flow_stub(side=1)
    stub._submit_target(-1, 50.0)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (-1, 50.0)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed: no entry
    stub._deferred_entry = (-1, 50.0)
    st.update(side=0, positions=[])
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", -1, 50.0)


def test_flat_entry_blocked_while_order_pending():
    stub, calls, _ = _flow_stub(side=0, pending=True)
    stub._submit_target(1, 50.0)
    assert calls == []


def test_stop_latch_closes_reduce_only_and_holds_until_flat():
    stub, calls, st = _flow_stub(side=1, avg=100.0)
    edge = 100.0 * (100.0 - 10.0) / 100.0
    assert not stub._stop_required(1, _hl_bar(101.0, edge + 0.01))
    assert stub._stop_required(1, _hl_bar(101.0, edge))
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    st.update(side=0, positions=[], pending=True)
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    st["pending"] = False
    stub._deferred_entry = (1, 50.0)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert stub._latch_exit(False) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_restart_position_without_average_entry_is_closed():
    stub, _, _ = _flow_stub(side=-1, positions=[])
    assert stub._stop_required(-1, _hl_bar(101.0, 99.0))


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_maps_fixed_unit_by_median_close():
    cfg = _preset()["strategy"]
    # 1 HYPE x 61.133 USDT median daily close / (100000 x 10).
    assert cfg["order_fraction"] == pytest.approx(1.0 * 61.133 / (100000.0 * 10.0), rel=1e-4)
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] >= 5.0
