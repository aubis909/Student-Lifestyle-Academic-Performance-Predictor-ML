import unittest

from predictor.model import FEATURES, input_frame, load_data


class PredictorTests(unittest.TestCase):
    def test_dataset_schema(self):
        X, y = load_data()
        self.assertEqual(list(X.columns), FEATURES)
        self.assertEqual(len(X), 395)
        self.assertEqual(len(X), len(y))
        self.assertTrue(y.between(0, 20).all())
        self.assertNotIn("G1", X.columns)
        self.assertNotIn("G2", X.columns)
        self.assertNotIn("G3", X.columns)

    def test_valid_input(self):
        values = dict(studytime=2, failures=0, absences=4, activities=1, freetime=3, goout=3)
        self.assertEqual(input_frame(values).shape, (1, len(FEATURES)))

    def test_invalid_input(self):
        values = dict(studytime=2, failures=0, absences=4, activities=1, freetime=3, goout=3)
        with self.assertRaises(ValueError):
            input_frame({**values, "absences": 94})
        with self.assertRaises(ValueError):
            input_frame({k: v for k, v in values.items() if k != "goout"})
        with self.assertRaises(ValueError):
            input_frame({**values, "studytime": 2.5})


if __name__ == "__main__":
    unittest.main()
