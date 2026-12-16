from functools import lru_cache
from pathlib import Path
import pickle

import numpy as np
import streamlit as st


MODEL_PATH = Path(__file__).resolve().parent / "medical_insurance_cost_predictor.sav"


@lru_cache(maxsize=1)
def load_model(model_path: Path = MODEL_PATH):
    """Lazily load the trained regression model from disk."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run `python train_model.py` first."
        )
    with open(model_path, "rb") as f:
        return pickle.load(f)


def validate_inputs(
    age: int, sex: int, bmi: float, children: int, smoker: int, region: int
) -> list[float]:
    """Validate domain ranges for medical insurance inputs."""
    if not (0 < age <= 120):
        raise ValueError("Age must be between 1 and 120.")
    if sex not in (0, 1):
        raise ValueError("Sex must be 0 (Female) or 1 (Male).")
    if not (10.0 <= bmi <= 80.0):
        raise ValueError("BMI must be between 10 and 80.")
    if children < 0:
        raise ValueError("Number of children cannot be negative.")
    if smoker not in (0, 1):
        raise ValueError("Smoker must be 0 (No) or 1 (Yes).")
    if region not in (0, 1, 2, 3):
        raise ValueError("Region must be 0, 1, 2, or 3.")
    return [float(age), float(sex), float(bmi), float(children), float(smoker), float(region)]


def medical_insurance_cost_prediction(input_data, model=None) -> float:
    """Predict medical insurance cost for a single validated feature vector."""
    estimator = model if model is not None else load_model()
    input_array = np.asarray(input_data, dtype=float).reshape(1, -1)
    prediction = estimator.predict(input_array)
    return float(prediction[0])


def main() -> None:
    st.title("Medical Insurance Prediction Web App")

    age = st.text_input("Age")
    sex = st.text_input("Sex: 0 -> Female, 1 -> Male")
    bmi = st.text_input("Body Mass Index")
    children = st.text_input("Number of Children")
    smoker = st.text_input("Smoker: 0 -> No, 1 -> Yes")
    region = st.text_input(
        "Region of Living: 0 -> NorthEast, 1 -> NorthWest, 2 -> SouthEast, 3 -> SouthWest"
    )

    if st.button("Predicted Medical Insurance Cost:"):
        try:
            features = validate_inputs(
                int(age), int(sex), float(bmi), int(children), int(smoker), int(region)
            )
            cost = medical_insurance_cost_prediction(features)
            st.success(f"Estimated Medical Insurance Cost: ${cost:,.2f}")
        except FileNotFoundError as exc:
            st.error(str(exc))
        except ValueError as exc:
            st.error(f"Invalid input: {exc}")


if __name__ == "__main__":
    main()
