import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.low_volatility_directional_buy import LowVolatilityDirectionalBuy
from strategies.low_volatility_directional_buy import LowVolatilityDirectionalBuyConfig
from strategies.low_volatility_directional_buy.strategy import long_entry_signal
from strategies.low_volatility_directional_buy.strategy import long_exit_signal


class LowVolatilityDirectionalBuyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        strategy = LowVolatilityDirectionalBuy(
            LowVolatilityDirectionalBuyConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
                fast_period=50,
                normal_period=100,
                slow_period=200,
                stop_loss_pct=4.0,
                take_profit_pct=8.0,
                warmup_days=1,
            ),
        )
        self.assertEqual(strategy.config.fast_period, 50)
        self.assertEqual(strategy.config.normal_period, 100)
        self.assertEqual(strategy.config.slow_period, 200)
        self.assertEqual(strategy.config.stop_loss_pct, 4.0)
        self.assertEqual(strategy.config.take_profit_pct, 8.0)

    def test_entry_preserves_alignment_direction_and_strict_comparison(self):
        self.assertTrue(long_entry_signal(fast=102.0, normal=100.0, slow=101.0))
        self.assertFalse(long_entry_signal(fast=99.0, normal=100.0, slow=101.0))
        self.assertFalse(long_entry_signal(fast=101.0, normal=100.0, slow=100.0))

    def test_exit_uses_close_and_strict_fixed_thresholds(self):
        self.assertFalse(
            long_exit_signal(close=96.0, entry_price=100.0, stop_loss_pct=4.0, take_profit_pct=8.0),
        )
        self.assertTrue(
            long_exit_signal(close=95.99, entry_price=100.0, stop_loss_pct=4.0, take_profit_pct=8.0),
        )
        self.assertFalse(
            long_exit_signal(close=108.0, entry_price=100.0, stop_loss_pct=4.0, take_profit_pct=8.0),
        )
        self.assertTrue(
            long_exit_signal(close=108.01, entry_price=100.0, stop_loss_pct=4.0, take_profit_pct=8.0),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_config = preset["strategy"]
        config = LowVolatilityDirectionalBuyConfig(
            instrument_id=InstrumentId.from_str(strategy_config["instrument_id"]),
            bar_type=BarType.from_str(strategy_config["bar_type"]),
            fast_period=strategy_config["fast_period"],
            normal_period=strategy_config["normal_period"],
            slow_period=strategy_config["slow_period"],
            stop_loss_pct=strategy_config["stop_loss_pct"],
            take_profit_pct=strategy_config["take_profit_pct"],
            order_fraction=strategy_config["order_fraction"],
            warmup_days=strategy_config["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)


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

from strategies.low_volatility_directional_buy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.LowVolatilityDirectionalBuy
CONFIG_CLS = strategy_module.LowVolatilityDirectionalBuyConfig
SIZE_METHOD = "_qty"
SLUG = "low-volatility-directional-buy"
LEGACY_NOTIONAL = 1.0
INVALID = [{"order_fraction": 1.2}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5},
           {"order_fraction": 0.8, "max_total_exposure_fraction": 0.5}]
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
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



# --- Close-based exit / latch behaviour (stubbed engine) -----------------------------
INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_exit_hit", "_latch_exit"]


def _market_bar(close):
    return SimpleNamespace(bar_type=BAR, close=SimpleNamespace(as_double=lambda: close))


class _Ind:
    def __init__(self, value):
        self.value = value

    def update_raw(self, close):
        pass


def _stub(*, long=False, pending=False, aligned=True, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=4.0,
                               take_profit_pct=8.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        cache=SimpleNamespace(positions_open=lambda **kw: positions if open_positions is None else open_positions),
        _exit_pending=False,
        _fast=_Ind(102.0 if aligned else 99.0), _normal=_Ind(100.0), _slow=_Ind(101.0),
        _update_indicators=lambda close: None, _indicators_ready=lambda: True,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _qty=lambda price: calls.append(("size", price)) or 1.0,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order["order_side"])),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls


def test_stop_from_actual_average_entry_latches_without_entry():
    stub, calls = _stub(long=True)
    Strategy.on_bar(stub, _market_bar(96.0))
    assert calls == []
    Strategy.on_bar(stub, _market_bar(95.99))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_take_profit_from_actual_average_entry_closes():
    stub, calls = _stub(long=True, avg_px_open=200.0)
    Strategy.on_bar(stub, _market_bar(216.0))
    assert calls == []
    Strategy.on_bar(stub, _market_bar(216.01))
    assert ("close", INSTRUMENT, True) in calls


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls = _stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls = _stub(pending=True)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    stub._has_pending_orders = lambda: False
    Strategy.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is False


def test_aligned_signal_while_long_does_not_add_exposure():
    stub, calls = _stub(long=True)
    Strategy.on_bar(stub, _market_bar(100.0))
    assert calls == []


def test_flat_aligned_signal_enters_through_sizing():
    stub, calls = _stub()
    Strategy.on_bar(stub, _market_bar(100.0))
    assert calls == [("size", 100.0), ("submit", OrderSide.BUY)]
    stub, calls = _stub(aligned=False)
    Strategy.on_bar(stub, _market_bar(100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
