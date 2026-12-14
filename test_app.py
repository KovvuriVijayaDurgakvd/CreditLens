
import unittest
from app import app


class CreditLensTests(unittest.TestCase):

    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def valid_applicant(self):
        return {
            "person_age": "30",
            "person_income": "60000",
            "person_home_ownership": "OWN",
            "person_emp_length": "6",
            "loan_intent": "EDUCATION",
            "loan_amnt": "5000",
            "cb_person_default_on_file": "N",
            "cb_person_cred_hist_length": "8"
        }

    def test_homepage_loads(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)

    def test_valid_application(self):
        response = self.client.post(
            "/predict",
            data=self.valid_applicant()
        )
        self.assertEqual(response.status_code, 200)

    def test_missing_input(self):
        data = self.valid_applicant()
        data.pop("person_income")

        response = self.client.post("/predict", data=data)
        self.assertEqual(response.status_code, 400)

    def test_invalid_numeric_input(self):
        data = self.valid_applicant()
        data["person_age"] = "invalid"

        response = self.client.post("/predict", data=data)
        self.assertEqual(response.status_code, 400)

    def test_invalid_category(self):
        data = self.valid_applicant()
        data["person_home_ownership"] = "INVALID"

        response = self.client.post("/predict", data=data)
        self.assertEqual(response.status_code, 400)

    def test_loan_income_ratio_limit(self):
        data = self.valid_applicant()
        data["loan_amnt"] = "17000"
        data["person_income"] = "18000"

        response = self.client.post("/predict", data=data)
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
