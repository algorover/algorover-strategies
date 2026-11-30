import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ema_long_only_g2iey import EmaLongOnlyG2ieyConfig, EmaLongOnlyG2iey


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = EmaLongOnlyG2ieyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.ema_len, 21)
        EmaLongOnlyG2iey(c)

    def test_warmup_bars_do_not_raise(self) -> None:
        import unittest.mock as mock
        from nautilus_trader.model.data import Bar
        from nautilus_trader.model.objects import Price, Quantity
        c = EmaLongOnlyG2ieyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        s = EmaLongOnlyG2iey(c)
        inst = type(
            "I",
            (),
            {
                "multiplier": 1.0,
                "min_quantity": 0.001,
                "min_notional": 5.0,
                "make_qty": lambda self, x, round_down=True: x,
            },
        )()
        object.__setattr__(s, "instrument", inst)

        class _P:
            def is_net_long(self, _):
                return False

            def is_net_short(self, _):
                return False

            def is_net_flat(self, _):
                return True

        with mock.patch.object(EmaLongOnlyG2iey, "portfolio", new_callable=mock.PropertyMock) as pf:
            pf.return_value = _P()
            for i in range(80):
                b = Bar(
                    c.bar_type,
                    Price.from_str("100"),
                    Price.from_str("101"),
                    Price.from_str("99"),
                    Price.from_str("100.5"),
                    Quantity.from_str("1"),
                    i,
                    i,
                )
                s.on_bar(b)




if __name__ == "__main__":
    unittest.main()
