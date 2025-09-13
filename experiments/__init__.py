# experiments/__init__.py
"""
Experimental pipeline module for coral reef ecosystem management system
Training, evaluation, and analysis utilities
"""

from .training_pipeline import TrainingPipeline, create_experiment_config
from .evaluation import ModelEvaluator, evaluate_model
from .analysis import ExperimentAnalyzer, analyze_results

__all__ = [
    'TrainingPipeline',
    'create_experiment_config',
    'ModelEvaluator',
    'evaluate_model',
    'ExperimentAnalyzer',
    'analyze_results'
]
