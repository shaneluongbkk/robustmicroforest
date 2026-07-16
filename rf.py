from shared_imports import *
from dt import DecisionTree

class RandomForest:

    def __init__(self, n_trees=100, max_features=None, min_samples_split=2):
        self.n_trees = n_trees
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        n_samples = X.shape[0]

        for _ in range(self.n_trees):
            # Boostrapping samples
            bootstrap_idxs = np.random.choice(n_samples, n_samples, replace=True)
            X_sample = X[bootstrap_idxs]
            y_sample = y[bootstrap_idxs]

            # Tree generation
            tree = DecisionTree(
                split_measure='SE',
                max_features=self.max_features,
                min_samples_split=self.min_samples_split
            )

            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):
        # Collect predictions
        tree_preds = np.array([tree.predict(X) for tree in self.trees])

        # Swap axes so we can evaluate all tree predictions for each individual instance
        tree_preds = np.swapaxes(tree_preds, 0, 1)

        # Majority voting
        y_pred = [Counter(sample_preds).most_common(1)[0][0] for sample_preds in tree_preds]
        return np.array(y_pred)