from joblib import load
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
import numpy as np

p = load("regresi_robust_berganda.pkl")
print("Loaded object type:", type(p))

if isinstance(p, Pipeline):
    print("Pipeline steps:")
    for name, est in p.steps:
        print(" -", name, ":", type(est))
    final = p.steps[-1][1]
else:
    print("Not a Pipeline; object:", p)
    final = p

print("\nFinal estimator type:", type(final))
print("Has coef_?", hasattr(final, "coef_"))
if hasattr(final, "coef_"):
    print("coef_ shape:", getattr(final, "coef_").shape)

print("Has intercept_?", hasattr(final, "intercept_"))
if hasattr(final, "intercept_"):
    print("intercept_:", getattr(final, "intercept_"))

if isinstance(p, TransformedTargetRegressor):
    print("This is a TransformedTargetRegressor")
    try:
        print("transformer:", type(p.transformer_))
    except Exception as e:
        print("Couldn't inspect transformer:", e)

# If pipeline contains FunctionTransformer or similar in preprocessing, show named_steps
try:
    print("\nNamed steps (if any):")
    print(getattr(p, "named_steps", {}))
except Exception:
    pass

# quick test predict with zeros
try:
    import pandas as pd
    feat = load("predictors_berganda.pkl")
    test = pd.DataFrame([[0]*len(feat)], columns=feat)
    print("\nTest input shape:", test.shape)
    pred = p.predict(test)
    print("Test prediction shape:", getattr(pred, 'shape', pred))
    print("Test prediction first:", pred[0])
except Exception as e:
    print("Could not run test predict:", e)
