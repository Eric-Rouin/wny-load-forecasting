"""The models that forecast every day, side by side, and which of them make the headline forecast.

Each gets the same data and weather. All but the transformer are retrained every morning
(wnyload/models.py); the transformer is loaded from the file wnyload.train_transformer made.
The page's name, color and description for each are in web/src/models.ts.
"""
MODELS = ("transformer", "lightgbm", "xgboost", "neural", "forest", "linear")
RETRAINED = tuple(m for m in MODELS if m != "transformer")
AVERAGE = "average"  # the headline forecast, chosen in experiments/transformer.py
IN_AVERAGE = ("lightgbm", "transformer")
