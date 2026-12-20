"""Three NumPy-based estimators for binary tabular classification."""

from .boosting import LogisticBoostingClassifier
from .knn import KNNClassifier
from .tree import CartClassifier

__all__ = ["CartClassifier", "KNNClassifier", "LogisticBoostingClassifier"]
