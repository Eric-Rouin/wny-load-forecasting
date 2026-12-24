"""The models that forecast every day, side by side, and which of them make the headline forecast.

Each gets the same data and weather. Most are retrained every morning (wnyload/models.py); the two
that need a graphics card for that are loaded from the files wnyload.train_models made.
The page's name, color and description for each are in web/src/models.ts.
"""
MODELS = ("chronos", "transformer", "lightgbm", "xgboost", "neural", "forest", "linear")
AVERAGE = "average"  # the headline forecast, chosen in experiments/pretrained.py
IN_AVERAGE = ("chronos", "transformer")
