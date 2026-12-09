import joblib, json

obj = joblib.load("models/xgb_tuned.pkl")
model = getattr(obj, "best_estimator_", obj)  # kalau yang tersimpan hasil RandomizedSearchCV
model.save_model("models/xgb_tuned.json")

sc = joblib.load("models/scaler.pkl")
with open("models/scaler.json", "w") as f:
    json.dump({"features": list(sc.feature_names_in_),
               "mean": sc.mean_.tolist(),
               "scale": sc.scale_.tolist()}, f, indent=2)

print("Model :", type(model).__name__, "| fitur:", model.n_features_in_)
print("Params:", {k: model.get_params()[k] for k in
      ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight"]})
print("Scaler:", len(sc.feature_names_in_), "fitur")
