"""Attribute estimators."""

from __future__ import annotations

from app.estimators.age_gender import AgeGenderEstimator
from app.estimators.base import Estimator
from app.estimators.language import LanguageEstimator

__all__ = ["AgeGenderEstimator", "Estimator", "LanguageEstimator"]
