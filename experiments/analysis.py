# experiments/analysis.py
"""
Experiment analysis utilities for coral reef ecosystem management system
Results analysis and visualization
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import logging
from datetime import datetime
import glob

logger = logging.getLogger(__name__)

class ExperimentAnalyzer:
    """
    Experiment analyzer for coral reef ecosystem management system
    
    This class provides comprehensive analysis capabilities for
    experimental results including performance trends, model comparisons,
    and statistical analysis.
    """
    
    def __init__(self, results_dir: str = "experiments/logs/"):
        """
        Initialize the experiment analyzer
        
        Args:
            results_dir: Directory containing experiment results
        """
        self.results_dir = Path(results_dir)
        self.experiments = self._load_experiments()
        
        logger.info(f"Experiment analyzer initialized with {len(self.experiments)} experiments")
    
    def _load_experiments(self) -> List[Dict[str, Any]]:
        """Load all experiment results"""
        
        experiments = []
        
        # Find all experiment directories
        experiment_dirs = [d for d in self.results_dir.iterdir() if d.is_dir()]
        
        for exp_dir in experiment_dirs:
            try:
                # Load configuration
                config_file = exp_dir / "config.yaml"
                if config_file.exists():
                    import yaml
                    with open(config_file, 'r') as f:
                        config = yaml.safe_load(f)
                else:
                    config = {}
                
                # Load results
                results_file = exp_dir / "results.json"
                if results_file.exists():
                    with open(results_file, 'r') as f:
                        results = json.load(f)
                else:
                    results = {}
                
                # Load training logs
                log_files = list(exp_dir.glob("*.log"))
                training_logs = []
                for log_file in log_files:
                    with open(log_file, 'r') as f:
                        training_logs.append(log_file.read())
                
                experiment = {
                    'name': exp_dir.name,
                    'directory': str(exp_dir),
                    'config': config,
                    'results': results,
                    'training_logs': training_logs,
                    'timestamp': exp_dir.name.split('_')[-1] if '_' in exp_dir.name else 'unknown'
                }
                
                experiments.append(experiment)
                
            except Exception as e:
                logger.warning(f"Failed to load experiment {exp_dir.name}: {e}")
        
        return experiments
    
    def analyze_performance_trends(self, 
                                 metric: str = 'val_loss',
                                 output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyze performance trends across experiments
        
        Args:
            metric: Metric to analyze
            output_dir: Directory to save analysis results
            
        Returns:
            Analysis results
        """
        logger.info(f"Analyzing performance trends for metric: {metric}")
        
        # Extract metric values
        trend_data = []
        for exp in self.experiments:
            if 'results' in exp and 'training' in exp['results']:
                training_results = exp['results']['training']
                if metric in training_results:
                    trend_data.append({
                        'experiment': exp['name'],
                        'timestamp': exp['timestamp'],
                        'value': training_results[metric],
                        'model_type': exp['config'].get('model', {}).get('type', 'unknown'),
                        'learning_rate': exp['config'].get('training', {}).get('learning_rate', 'unknown'),
                        'batch_size': exp['config'].get('data', {}).get('batch_size', 'unknown')
                    })
        
        if not trend_data:
            logger.warning(f"No data found for metric: {metric}")
            return {}
        
        # Create DataFrame
        df = pd.DataFrame(trend_data)
        
        # Create trend plot
        plt.figure(figsize=(12, 6))
        
        # Plot by model type
        model_types = df['model_type'].unique()
        colors = plt.cm.Set1(np.linspace(0, 1, len(model_types)))
        
        for i, model_type in enumerate(model_types):
            model_data = df[df['model_type'] == model_type]
            plt.plot(model_data['timestamp'], model_data['value'], 
                    marker='o', label=model_type, color=colors[i])
        
        plt.xlabel('Experiment Timestamp')
        plt.ylabel(metric)
        plt.title(f'Performance Trends - {metric}')
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # Save plot
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            plot_path = output_path / f"performance_trends_{metric}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        # Statistical analysis
        stats = {
            'mean': df['value'].mean(),
            'std': df['value'].std(),
            'min': df['value'].min(),
            'max': df['value'].max(),
            'best_experiment': df.loc[df['value'].idxmin(), 'experiment'],
            'worst_experiment': df.loc[df['value'].idxmax(), 'experiment']
        }
        
        results = {
            'metric': metric,
            'data': trend_data,
            'statistics': stats,
            'dataframe': df.to_dict('records')
        }
        
        logger.info(f"Performance trend analysis completed for {metric}")
        return results
    
    def compare_models(self, 
                      metric: str = 'val_iou',
                      output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Compare different models
        
        Args:
            metric: Metric to compare
            output_dir: Directory to save comparison results
            
        Returns:
            Comparison results
        """
        logger.info(f"Comparing models using metric: {metric}")
        
        # Group experiments by model type
        model_results = {}
        
        for exp in self.experiments:
            if 'results' in exp and 'evaluation' in exp['results']:
                eval_results = exp['results']['evaluation']
                model_type = exp['config'].get('model', {}).get('type', 'unknown')
                
                if model_type not in model_results:
                    model_results[model_type] = []
                
                # Extract metric value
                if 'overall_metrics' in eval_results and metric in eval_results['overall_metrics']:
                    metric_value = eval_results['overall_metrics'][metric]['mean']
                    model_results[model_type].append({
                        'experiment': exp['name'],
                        'value': metric_value,
                        'config': exp['config']
                    })
        
        if not model_results:
            logger.warning(f"No data found for metric: {metric}")
            return {}
        
        # Calculate statistics for each model
        comparison_stats = {}
        for model_type, results in model_results.items():
            values = [r['value'] for r in results]
            comparison_stats[model_type] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'count': len(values),
                'best_experiment': results[np.argmax(values)]['experiment']
            }
        
        # Create comparison plot
        plt.figure(figsize=(10, 6))
        
        model_types = list(comparison_stats.keys())
        means = [comparison_stats[mt]['mean'] for mt in model_types]
        stds = [comparison_stats[mt]['std'] for mt in model_types]
        
        bars = plt.bar(model_types, means, yerr=stds, capsize=5, alpha=0.7)
        plt.xlabel('Model Type')
        plt.ylabel(metric)
        plt.title(f'Model Comparison - {metric}')
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for bar, mean in zip(bars, means):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{mean:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        # Save plot
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            plot_path = output_path / f"model_comparison_{metric}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        results = {
            'metric': metric,
            'comparison_stats': comparison_stats,
            'model_results': model_results
        }
        
        logger.info(f"Model comparison completed for {metric}")
        return results
    
    def analyze_hyperparameter_impact(self, 
                                    hyperparameter: str,
                                    metric: str = 'val_iou',
                                    output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyze the impact of a hyperparameter on performance
        
        Args:
            hyperparameter: Hyperparameter to analyze
            metric: Metric to analyze
            output_dir: Directory to save analysis results
            
        Returns:
            Analysis results
        """
        logger.info(f"Analyzing impact of {hyperparameter} on {metric}")
        
        # Extract hyperparameter values and metric values
        impact_data = []
        
        for exp in self.experiments:
            if 'results' in exp and 'evaluation' in exp['results']:
                eval_results = exp['results']['evaluation']
                
                # Extract hyperparameter value
                hyperparam_value = self._extract_hyperparameter_value(exp['config'], hyperparameter)
                
                if hyperparam_value is not None:
                    # Extract metric value
                    if 'overall_metrics' in eval_results and metric in eval_results['overall_metrics']:
                        metric_value = eval_results['overall_metrics'][metric]['mean']
                        
                        impact_data.append({
                            'experiment': exp['name'],
                            'hyperparameter': hyperparam_value,
                            'metric': metric_value,
                            'model_type': exp['config'].get('model', {}).get('type', 'unknown')
                        })
        
        if not impact_data:
            logger.warning(f"No data found for hyperparameter: {hyperparameter}")
            return {}
        
        # Create DataFrame
        df = pd.DataFrame(impact_data)
        
        # Create scatter plot
        plt.figure(figsize=(10, 6))
        
        # Plot by model type
        model_types = df['model_type'].unique()
        colors = plt.cm.Set1(np.linspace(0, 1, len(model_types)))
        
        for i, model_type in enumerate(model_types):
            model_data = df[df['model_type'] == model_type]
            plt.scatter(model_data['hyperparameter'], model_data['metric'], 
                       label=model_type, color=colors[i], alpha=0.7)
        
        plt.xlabel(hyperparameter)
        plt.ylabel(metric)
        plt.title(f'Hyperparameter Impact - {hyperparameter} vs {metric}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Add trend line
        if len(df) > 1:
            z = np.polyfit(df['hyperparameter'], df['metric'], 1)
            p = np.poly1d(z)
            plt.plot(df['hyperparameter'], p(df['hyperparameter']), "r--", alpha=0.8)
        
        plt.tight_layout()
        
        # Save plot
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            plot_path = output_path / f"hyperparameter_impact_{hyperparameter}_{metric}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        # Calculate correlation
        correlation = df['hyperparameter'].corr(df['metric'])
        
        results = {
            'hyperparameter': hyperparameter,
            'metric': metric,
            'correlation': correlation,
            'data': impact_data,
            'dataframe': df.to_dict('records')
        }
        
        logger.info(f"Hyperparameter impact analysis completed for {hyperparameter}")
        return results
    
    def _extract_hyperparameter_value(self, config: Dict[str, Any], hyperparameter: str) -> Optional[Any]:
        """Extract hyperparameter value from config"""
        
        # Handle nested hyperparameters
        if '.' in hyperparameter:
            parts = hyperparameter.split('.')
            value = config
            for part in parts:
                if isinstance(value, dict) and part in value:
                    value = value[part]
                else:
                    return None
            return value
        else:
            # Handle top-level hyperparameters
            if hyperparameter in config:
                return config[hyperparameter]
            
            # Check common nested locations
            for section in ['training', 'model', 'data']:
                if section in config and hyperparameter in config[section]:
                    return config[section][hyperparameter]
        
        return None
    
    def generate_report(self, output_dir: str = "analysis_reports/") -> str:
        """
        Generate comprehensive analysis report
        
        Args:
            output_dir: Directory to save the report
            
        Returns:
            Path to generated report
        """
        logger.info("Generating comprehensive analysis report...")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Generate timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = output_path / f"analysis_report_{timestamp}.html"
        
        # Create HTML report
        html_content = self._create_html_report()
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"Analysis report generated: {report_path}")
        return str(report_path)
    
    def _create_html_report(self) -> str:
        """Create HTML report content"""
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Coral Reef Ecosystem Management - Experiment Analysis Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1, h2, h3 {{ color: #2c3e50; }}
                .summary {{ background-color: 
