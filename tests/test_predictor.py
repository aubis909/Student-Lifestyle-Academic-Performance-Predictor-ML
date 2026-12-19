import unittest

from predictor.model import FEATURES, input_frame, load_data
from predictor import synthetic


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

    def test_synthetic_reproducibility_and_bounds(self):
        import pandas as pd

        generated = synthetic.generate()
        pd.testing.assert_frame_equal(generated, synthetic.generate())
        self.assertEqual(len(generated), 2000)
        self.assertTrue((generated.social_hours <= generated.screen_hours).all())
        self.assertTrue(generated.marks.between(0, 20).all())
        X, y = synthetic.load_data()
        self.assertEqual(list(X.columns), synthetic.FEATURES)
        self.assertEqual(len(X), len(y))

    def test_synthetic_input_validation(self):
        values = dict(study_hours=4, sleep_hours=7, attendance=80,
                      screen_hours=3, social_hours=2, stress_level=3)
        self.assertEqual(synthetic.input_frame(values).shape, (1, 6))
        with self.assertRaises(ValueError):
            synthetic.input_frame({**values, "social_hours": 4})


if __name__ == "__main__":
    unittest.main()
