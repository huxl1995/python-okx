"""Offline regressions: all exchange calls are mocked."""
import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

from dline.execution import order_quantity
from binanace.future import account


class TestOrderQuantity(unittest.TestCase):
    def test_non_power_of_ten_step(self):
        for sign in (-1, 1):
            self.assertEqual(order_quantity('10', '3', sign, '0.05'), Decimal('3.30') * sign)
            self.assertEqual(order_quantity('11', '1', sign, '5'), Decimal('10') * sign)

    def test_small_order_and_standard_step(self):
        self.assertEqual(order_quantity('1', '10000', 1, '.001'), 0)
        self.assertEqual(order_quantity('100', '3', -1, '.001'), Decimal('-33.333'))

    def test_invalid_inputs_fail_closed(self):
        for args in [(1, 0, 1, '.01'), (-1, 10, 1, '.01'), (1, 10, 1, 0),
                     ('NaN', 10, 1, '.01'), (1, 'Infinity', 1, '.01'), (1, 10, 0, '.01')]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                order_quantity(*args)


class TestPositionRead(unittest.TestCase):
    def test_request_failure_is_not_flat(self):
        with patch.object(account, 'client') as client:
            client.rest_api.account_information_v3.side_effect = OSError('offline')
            with self.assertRaises(RuntimeError):
                account.get_position_info('ETHUSDT')

    def test_malformed_response_is_not_flat(self):
        with patch.object(account, 'client') as client:
            client.rest_api.account_information_v3.return_value.data.return_value = SimpleNamespace()
            with self.assertRaises(RuntimeError):
                account.get_position_info('ETHUSDT')

    def test_valid_empty_positions(self):
        with patch.object(account, 'client') as client:
            client.rest_api.account_information_v3.return_value.data.return_value = SimpleNamespace(positions=[])
            self.assertEqual(account.get_position_info('ETHUSDT')['position_amt'], 0)

    def test_valid_position(self):
        with patch.object(account, 'client') as client:
            client.rest_api.account_information_v3.return_value.data.return_value = SimpleNamespace(
                positions=[SimpleNamespace(symbol='ETHUSDT', position_amt='-2', entry_price='3000')])
            self.assertEqual(account.get_position_info('ETHUSDT'), {'position_amt': -2., 'entry_price': 3000.})
