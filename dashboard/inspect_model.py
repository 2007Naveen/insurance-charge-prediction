from pathlib import Path

import joblib


model_path = (
    Path(__file__).parent / "models" / "insurance_model_feature_engineered.pkl"
)
model = joblib.load(model_path)

print("MODEL LOADED SUCCESSFULLY")
print(f"Model type: {type(model).__module__}.{type(model).__qualname__}")

features = getattr(model, "feature_names_in_", None)
steps = getattr(model, "steps", None)
if features is None and steps:
    preprocessor = dict(steps).get("preprocessor")
    if preprocessor is not None:
        features = getattr(preprocessor, "feature_names_in_", None)

if features is None:
    raise RuntimeError("The loaded model does not expose its expected input feature names.")

print(f"Expected features: {list(features)}")

if steps:
    step_types = [
        f"{name}: {type(step).__module__}.{type(step).__qualname__}"
        for name, step in steps
    ]
    print(f"Pipeline steps: {', '.join(step_types)}")
else:
    print("Pipeline steps: none")

print("MODEL INSPECTION COMPLETED")
