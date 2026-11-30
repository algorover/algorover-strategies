from collections import deque
from decimal import Decimal as D
import unittest
from ..signals import strongest_positive


def history(*prices):
    return deque((i * 60, D(str(price))) for i, price in enumerate(prices))


class SignalTests(unittest.TestCase):
    def test_relative_return_compares_different_price_scales(self):
        self.assertEqual(strongest_positive({'BTC':history(60000,60300,60600),'ETH':history(3000,3030,3060),'SOL':history(150,150,150)}),'ETH')

    def test_nonpositive_returns_select_cash(self):
        self.assertIsNone(strongest_positive({'BTC':history(100,100,99),'ETH':history(10,10,10)}))

    def test_equal_positive_returns_use_configured_order(self):
        self.assertEqual(strongest_positive({'SOL':history(100,101,102),'BTC':history(200,202,204)}),'SOL')
