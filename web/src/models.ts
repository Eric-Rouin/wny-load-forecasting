// Everything the page says about each forecast. The ids match wnyload/lineup.py.

export type Id = "average" | "transformer" | "lightgbm" | "xgboost" | "neural" | "forest" | "linear" | "nyiso";

/** What sets each one apart. Colors are in styles.css; each forecast keeps its own everywhere. */
export const FORECASTS: Record<Id, { name: string; kind: string; about: string }> = {
  average: {
    name: "Average of two",
    kind: "LightGBM and the transformer",
    about: "",
  },
  nyiso: {
    name: "NYISO",
    kind: "The grid operator’s own forecast",
    about: "",
  },
  transformer: {
    name: "Transformer",
    kind: "Neural network that reads the recent past in order",
    about:
      "The design behind today’s AI chatbots, built small in PyTorch. It reads the last three days hour by hour and works out for itself which hours matter. It’s trained on a graphics card about twice a year.",
  },
  lightgbm: {
    name: "LightGBM",
    kind: "Boosted decision trees",
    about:
      "Builds 600 small decision trees, each one correcting the mistakes of those before it. It’s quick to train and a common first choice for data in tables.",
  },
  xgboost: {
    name: "XGBoost",
    kind: "Boosted decision trees",
    about: "The same idea as LightGBM from a different library, so the two usually land close together.",
  },
  neural: {
    name: "Neural network",
    kind: "Feed-forward layers",
    about:
      "A simpler PyTorch network that sees one hour at a time. It learns daily and weather patterns well, but is slow to notice when overall demand drifts up or down.",
  },
  forest: {
    name: "Random forest",
    kind: "Independent decision trees",
    about:
      "Grows 200 large trees separately and averages them. That makes it steady, but slow to follow changes in demand, like the simpler neural network.",
  },
  linear: {
    name: "Linear regression",
    kind: "A weighted sum for each hour of the day",
    about: "The simplest and easiest to explain: every input gets a fixed weight. It trains in under a second.",
  },
};

export const IDS = Object.keys(FORECASTS) as Id[];
export const color = (id: Id) => `var(--${id})`;
export const DEFAULT: Id[] = ["average", "nyiso", "transformer", "lightgbm"];
