"""Offline checks for range integrity. No online test is run by unittest."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

import quickcheck as q


class Part(BytesIO):
    def __init__(self, data, status=206, region='bytes 5-8/10'):
        super().__init__(data)
        self.status = status
        self.headers = {'Content-Range': region}


class SmallCheckTests(TestCase):
    def test_opt_in(self):
        with patch('sys.argv', ['quickcheck.py']), patch.object(q, 'fetch') as request:
            with redirect_stdout(StringIO()):
                q.main()
        request.assert_not_called()

    def test_range_and_digest(self):
        pin = 4, sha256(b'abcd').hexdigest()
        with patch.dict(q.PINS, {'demo': pin}):
            self.assertEqual(q.read_part(Part(b'abcd'), 'demo', (5, 8, 10)), b'abcd')
            self.assertEqual(q.read_part(Part(b'abcd', 200), 'demo'), b'abcd')
            for bad in (Part(b'abcd', 200), Part(b'abcd', 206, 'bytes 6-9/10'),
                        Part(b'abcd', 206, 'bytes 5-8/11'), Part(b'abce'),
                        Part(b'abc'), Part(b'abcde')):
                with self.assertRaises(ValueError):
                    q.read_part(bad, 'demo', (5, 8, 10))
            with self.assertRaises(ValueError):
                q.read_part(Part(b'abcd'), 'demo')

    def test_range_required_before_read(self):
        bad = Part(b'extra', 200)
        with self.assertRaises(ValueError):
            q.read_part(bad, 'ppm_field', (0, 1, 2))
        self.assertEqual(bad.tell(), 0)
