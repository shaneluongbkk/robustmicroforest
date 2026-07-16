from shared_imports import *
from dt import DecisionTree

class RMDT:

    def __init__(self, N, n):
        self.N = N # Number of standard decision trees
        self.n = n # Number of MCDTs (Minority Condensation Decision Trees)
        self.trees = []
        self.minority_class = None

    def fit(self, X, y):
        self.trees = []

        # Identify majority and minority classes robustly
        class_counts = Counter(y)
        unique_classes = list(class_counts.keys())

        if len(unique_classes) == 2 and class_counts[unique_classes[0]] == class_counts[unique_classes[1]]:
            # If perfectly balanced, arbitrarily choose distinct classes
            self.minority_class = unique_classes[1]
            majority_class = unique_classes[0]
        else:
            # Standard imbalanced lookup
            self.minority_class = min(class_counts, key=class_counts.get)
            majority_class = max(class_counts, key=class_counts.get)

        minority_idxs = np.where(y == self.minority_class)[0]
        majority_idxs = np.where(y == majority_class)[0]
        total_trees = self.N + self.n
        
        for i in range(total_trees):
            if i < self.n:
                # Part 1: Bootstrapping for MCDT (Imbalanced subsamples)
                # Keep all minorities, bootstrap majorities randomly (ignoring balance)
                bootstrapped_majority_idxs = np.random.choice(majority_idxs, size=len(majority_idxs), replace=True)
                subsample_idxs = np.concatenate([minority_idxs, bootstrapped_majority_idxs])

                # Build MCDT using MCE as splitting condition
                tree = DecisionTree(split_measure='MCE')
                tree.fit(X[subsample_idxs], y[subsample_idxs], minority_class=self.minority_class)
                self.trees.append(tree)

            else:
                # Part 2: Bootstrapping for Standard DT (Balanced subsamples)
                # Keep all minorities, bootstrap majorities until counts are equal
                bootstrapped_majority_idxs = np.random.choice(majority_idxs, size=len(minority_idxs), replace=True)
                subsample_idxs = np.concatenate([minority_idxs, bootstrapped_majority_idxs])

                # Build standard Decision Tree using SE
                tree = DecisionTree(split_measure='SE')
                tree.fit(X[subsample_idxs], y[subsample_idxs], minority_class=self.minority_class)
                self.trees.append(tree)

    def predict(self, X):
        # Combine the predictions of both forests (F1 U F2)
        tree_preds = np.array([tree.predict(X) for tree in self.trees])

        # Majority voting
        tree_preds = np.swapaxes(tree_preds, 0, 1)
        y_pred = [Counter(tree_pred).most_common(1)[0][0] for tree_pred in tree_preds]
        return np.array(y_pred)