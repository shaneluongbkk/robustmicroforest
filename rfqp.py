from shared_imports import *
from dt import DecisionTree

class RFQP:

    def __init__(self, n_subsets, minority_class=1, max_depth=20):
        self.n_subsets = n_subsets
        self.minority_class = minority_class
        self.max_depth = max_depth
        self.forest = []

    def _quartile_pattern_bootstrapping(self, X, y):
        # Partition D into D_Minor and D_Major
        minority_mask = (y == self.minority_class)
        X_min, y_min = X[minority_mask], y[minority_mask]
        X_maj, y_maj = X[~minority_mask], y[~minority_mask]

        if len(X_min) < 4:
            return [(X, y)]

        # Compute MOFs of all instances in D_Minor
        mof_lib = MOF() # pymof
        mof_lib.fit(X_min)
        mof_scores = mof_lib.decision_scores_

        # Put D_Minor into 4 quartiles: D_Q1, D_Q2, D_Q3, D_Q4
        quartiles_series = pd.qcut(pd.Series(mof_scores), q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'], duplicates='drop')
        quartiles = quartiles_series.to_numpy()

        Q1_mask = (quartiles == 'Q1')
        Q23_mask = (quartiles == 'Q2') | (quartiles == 'Q3')
        Q4_mask = (quartiles == 'Q4')

        # Unpack the (X, y) components immediately to avoid stacking tuples
        D_Q1_X, D_Q1_y = X_min[Q1_mask], y_min[Q1_mask]
        D_Q23_X, D_Q23_y = X_min[Q23_mask], y_min[Q23_mask]
        D_Q4_X, D_Q4_y = X_min[Q4_mask], y_min[Q4_mask] # Outliers and border instances are preserved

        # 4 & 5. Merge Q1 with D_Major
        # Merge D_Q1 and D_Major -> D_Q1M 
        D_Q1M_X = np.vstack((D_Q1_X, X_maj))
        D_Q1M_y = np.hstack((D_Q1_y, y_maj))

        bootstrap_collection = []

        # Perform 'n' bootstraps
        for _ in range(self.n_subsets):
            # Bootstrap D_Q23
            if D_Q23_X.shape[0] > 0:
                boot_Q23_X, boot_Q23_y = resample(D_Q23_X, D_Q23_y, random_state=None)
            else:
                boot_Q23_X, boot_Q23_y = np.empty((0, X.shape[1]), dtype=X.dtype), np.empty(0, dtype=y.dtype)

            # Bootstrap D_Q1M
            if D_Q1M_X.shape[0] > 0:
                boot_Q1M_X, boot_Q1M_y = resample(D_Q1M_X, D_Q1M_y, random_state=None)
            else:
                boot_Q1M_X, boot_Q1M_y = np.empty((0, X.shape[1]), dtype=X.dtype), np.empty(0, dtype=y.dtype)

            # 7. Merge D_Q23(boot), D_Q1M(boot), and D_Q4 (kept whole, without bootstrap)
            current_subset_X_parts = [arr for arr in [boot_Q23_X, boot_Q1M_X, D_Q4_X] if arr.shape[0] > 0]
            current_subset_y_parts = [arr for arr in [boot_Q23_y, boot_Q1M_y, D_Q4_y] if arr.shape[0] > 0]

            # Use vstack/hstack only if there are parts to stack
            if current_subset_X_parts:
                subset_X = np.vstack(current_subset_X_parts)
            else:
                subset_X = np.empty((0, X.shape[1]), dtype=X.dtype)

            if current_subset_y_parts:
                subset_y = np.hstack(current_subset_y_parts)
            else:
                subset_y = np.empty(0, dtype=y.dtype)

            # If, after merging, a subset is empty, it cannot be used for training.
            if subset_X.shape[0] == 0 or subset_y.shape[0] == 0:
                continue # Skip this bootstrap iteration

            bootstrap_collection.append((subset_X, subset_y))

        # Raise an error if no valid subsets were generated, provided the initial input wasn't empty
        if not bootstrap_collection and (X.shape[0] > 0 and y.shape[0] > 0):
             raise ValueError("No valid bootstrapped subsets could be created. Check data, minority class size, or parameters.")

        return bootstrap_collection

    def fit(self, X, y):
        self.forest = []
        subsets = self._quartile_pattern_bootstrapping(X, y)

        for subset_X, subset_y in subsets:
            if subset_X.shape[0] == 0 or subset_y.shape[0] == 0:
                continue # Skip training if the subset is empty

            # Tree 1: Standard Decision Tree
            dt = DecisionTree(split_measure='SE')
            dt.fit(subset_X, subset_y)

            # Tree 2: Minority Condensation Decision Tree (MCDT)
            mcdt = DecisionTree(split_measure='MCE')
            mcdt.fit(subset_X, subset_y)

            # Add both trees to the ensemble
            self.forest.extend([dt, mcdt])

    def predict(self, X):
        # Handle case where forest might be empty if fit failed to generate trees
        if not self.forest:
            # If no trees were trained, return a default prediction (e.g., all 0s)
            return np.zeros(X.shape[0], dtype=int)

        predictions = np.array([tree.predict(X) for tree in self.forest])
        majority_vote, _ = mode(predictions, axis=0, keepdims=False)
        return majority_vote