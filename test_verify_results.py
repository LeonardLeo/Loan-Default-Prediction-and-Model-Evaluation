import tempfile
import unittest
from pathlib import Path

from PIL import Image

from verify_results import compare, chart_difference


class PublicationTests(unittest.TestCase):
    def test_exact_structure(self):
        compare({"a": [1, .2, None]}, {"a": [1, .20000001, None]})
        for actual in ({"a": [2, .2, None]}, {"a": [1, .3, None]},
                       {"a": [1, .2]}, {"b": [1, .2, None]}):
            with self.assertRaises(ValueError):
                compare({"a": [1, .2, None]}, actual)

    def test_chart_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory)/"a.jpg", Path(directory)/"b.png"
            Image.new("RGB", (600, 400), "white").save(a)
            Image.new("RGB", (900, 600), "white").save(b)
            self.assertLess(chart_difference(a, b), 1)
            Image.new("RGB", (900, 600), "black").save(b)
            self.assertGreater(chart_difference(a, b), 6)
            Image.new("RGB", (600, 600), "white").save(b)
            with self.assertRaises(ValueError):
                chart_difference(a, b)


if __name__ == "__main__":
    unittest.main()
