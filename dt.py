# 15 Jul
import numpy as np
from collections import Counter

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

class DecisionTree:
    def __init__(self, split_measure='SE', max_features=None, min_samples_split=2, max_depth=20, n_bins=32):
        self.split_measure = split_measure 
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_bins = n_bins  # Num of bins for pre-binning (splitting boost)
        self.root = None
        self.minority_class = None

    def fit(self, X, y, sample_weight=None, minority_class=None):
        self.minority_class = minority_class
        n_samples, self.n_features = X.shape
        
        # max_features <= features 
        if self.max_features is None:
            self.max_features = int(np.sqrt(self.n_features))
        self.max_features = min(self.max_features, self.n_features)

        # RF advanced algorithms
        if sample_weight is None:
            sample_weight = np.ones(n_samples, dtype=np.float64)
        else:
            sample_weight = np.array(sample_weight, dtype=np.float64)

        # Pre-binning
        self.bin_thresholds = []
        for i in range(self.n_features):
            unique_vals = np.unique(X[:, i])
            if len(unique_vals) <= self.n_bins:
                self.bin_thresholds.append(unique_vals)
            else:
                percentiles = np.linspace(0, 100, self.n_bins)
                self.bin_thresholds.append(np.percentile(X[:, i], percentiles))

        self.root = self._grow_tree(X, y, sample_weight, depth=0)

    def _grow_tree(self, X, y, sample_weight, depth=0):
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))

        # Stop condition
        if n_labels == 1 or n_samples < self.min_samples_split or depth >= self.max_depth:
            return Node(value=self._weighted_most_common_label(y, sample_weight))

        # Feature bagging
        feat_idxs = np.random.choice(n_feats, self.max_features, replace=False)
        best_feat, best_thresh = self._best_split(X, y, sample_weight, feat_idxs)

        # If Gain not > 0, no split done
        if best_feat is None:
            return Node(value=self._weighted_most_common_label(y, sample_weight))

        left_idxs, right_idxs = self._split(X[:, best_feat], best_thresh)

        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return Node(value=self._weighted_most_common_label(y, sample_weight))

        left = self._grow_tree(X[left_idxs, :], y[left_idxs], sample_weight[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], sample_weight[right_idxs], depth + 1)
        return Node(feature=best_feat, threshold=best_thresh, left=left, right=right)

    def _calculate_weighted_impurity(self, y, sample_weight):
        total_weight = np.sum(sample_weight)
        if total_weight == 0:
            return 0

        classes = np.unique(y)
        ps = []
        for c in classes:
            c_weight = np.sum(sample_weight[y == c])
            ps.append(c_weight / total_weight)
        
        ps = np.array(ps)

        if self.split_measure == 'SE':
            return -np.sum(ps * np.log2(ps + 1e-15))
        elif self.split_measure == 'Gini':
            return 1.0 - np.sum(ps ** 2)
        elif self.split_measure == 'MCE':
            return -np.sum(ps * np.log2(ps + 1e-15))
        else:
            raise ValueError(f"Unsupported split_measure: {self.split_measure}")

    def _best_split(self, X, y, sample_weight, feat_idxs):
        best_gain = 1e-7
        split_idx, split_threshold = None, None
        parent_impurity = self._calculate_weighted_impurity(y, sample_weight)

        for feat_idx in feat_idxs:
            X_column = X[:, feat_idx]
            thresholds = self.bin_thresholds[feat_idx]

            for thr in thresholds:
                gain = self._information_gain_optimized(X_column, y, sample_weight, thr, parent_impurity)
                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_threshold = thr

        return split_idx, split_threshold

    def _information_gain_optimized(self, X_column, y, sample_weight, threshold, parent_impurity):
        left_idxs, right_idxs = self._split(X_column, threshold)
        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return 0

        w_total = np.sum(sample_weight)
        w_l = np.sum(sample_weight[left_idxs])
        w_r = np.sum(sample_weight[right_idxs])

        if w_total == 0:
            return 0

        if self.split_measure == 'MCE':
            e_l = self._mce_filter_weighted_impurity(X_column[left_idxs], y[left_idxs], sample_weight[left_idxs])
            e_r = self._mce_filter_weighted_impurity(X_column[right_idxs], y[right_idxs], sample_weight[right_idxs])
        else:
            e_l = self._calculate_weighted_impurity(y[left_idxs], sample_weight[left_idxs])
            e_r = self._calculate_weighted_impurity(y[right_idxs], sample_weight[right_idxs])

        child_impurity = (w_l / w_total) * e_l + (w_r / w_total) * e_r
        return parent_impurity - child_impurity

    def _split(self, X_column, split_thresh):
        left_idxs = np.where(X_column <= split_thresh)[0]
        right_idxs = np.where(X_column > split_thresh)[0]
        return left_idxs, right_idxs

    def _mce_filter_weighted_impurity(self, X_column, y, sample_weight):
        if self.minority_class is None or len(y) == 0:
            return self._calculate_weighted_impurity(y, sample_weight)

        minority_mask = (y == self.minority_class)
        majority_mask = ~minority_mask
        minority_vals = X_column[minority_mask]

        if len(minority_vals) == 0:
            return self._calculate_weighted_impurity(y, sample_weight)

        Q1 = np.percentile(minority_vals, 25)
        Q3 = np.percentile(minority_vals, 75)
        IQR = Q3 - Q1
        lower_fence = Q1 - 1.5 * IQR
        upper_fence = Q3 + 1.5 * IQR

        condensed_minority_mask = minority_mask & (X_column >= lower_fence) & (X_column <= upper_fence)
        combined_mask = condensed_minority_mask | majority_mask

        return self._calculate_weighted_impurity(y[combined_mask], sample_weight[combined_mask])

    def _weighted_most_common_label(self, y, sample_weight):
        if len(y) == 0:
            return self.minority_class if self.minority_class is not None else 0
        
        classes = np.unique(y)
        class_weights = {c: np.sum(sample_weight[y == c]) for c in classes}
        return max(class_weights, key=class_weights.get)

    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _traverse_tree(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)