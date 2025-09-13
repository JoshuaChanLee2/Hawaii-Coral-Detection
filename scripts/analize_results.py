# scripts/analyze_results.py
"""
Results analysis script for coral reef ecosystem management system
Experiment analysis and visualization
"""

#!/usr/bin/env python3

import argparse
import sys
import os
import logging
from pathlib import Path
from typing import Optional

# Add project root to Python path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.analysis import ExperimentAnalyzer

def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration"""
    
    # Create logs directory
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'analysis.log'),
            logging.StreamHandler()
        ]
    )

def main():
    """Main analysis function"""
    
    parser = argparse.ArgumentParser(
        description='Coral reef ecosystem management system results analysis',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Analysis type
    parser.add_argument('--analysis-type', type=str, required=True,
                       choices=['trends', 'compare', 'hyperparameter', 'report'],
                       help='Type of analysis to perform')
    
    # Input configuration
    parser.add_argument('--results-dir', type=str, default='experiments/logs/',
                       help='Directory containing experiment results')
    parser.add_argument('--output-dir', type=str, default='analysis_results/',
                       help='Output directory for analysis results')
    
    # Analysis parameters
    parser.add_argument('--metric', type=str, default='val_iou',
                       help='Metric to analyze')
    parser.add_argument('--hyperparameter', type=str, default='learning_rate',
                       help='Hyperparameter to analyze (for hyperparameter analysis)')
    
    # Date range for report
    parser.add_argument('--start-date', type=str,
                       help='Start date for report (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str,
                       help='End date for report (YYYY-MM-DD)')
    
    # Logging
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    try:
        # Initialize analyzer
        logger.info("Initializing experiment analyzer...")
        analyzer = ExperimentAnalyzer(args.results_dir)
        
        if args.analysis_type == 'trends':
            # Performance trends analysis
            logger.info(f"Analyzing performance trends for metric: {args.metric}")
            results = analyzer.analyze_performance_trends(
                metric=args.metric,
                output_dir=args.output_dir
            )
            
            if results:
                logger.info("Performance trends analysis completed")
                logger.info(f"Best experiment: {results['statistics']['best_experiment']}")
                logger.info(f"Worst experiment: {results['statistics']['worst_experiment']}")
            else:
                logger.warning("No data found for trends analysis")
        
        elif args.analysis_type == 'compare':
            # Model comparison analysis
            logger.info(f"Comparing models using metric: {args.metric}")
            results = analyzer.compare_models(
                metric=args.metric,
                output_dir=args.output_dir
            )
            
            if results:
                logger.info("Model comparison completed")
                for model_type, stats in results['comparison_stats'].items():
                    logger.info(f"{model_type}: {stats['mean']:.4f} ± {stats['std']:.4f}")
            else:
                logger.warning("No data found for model comparison")
        
        elif args.analysis_type == 'hyperparameter':
            # Hyperparameter impact analysis
            logger.info(f"Analyzing impact of {args.hyperparameter} on {args.metric}")
            results = analyzer.analyze_hyperparameter_impact(
                hyperparameter=args.hyperparameter,
                metric=args.metric,
                output_dir=args.output_dir
            )
            
            if results:
                logger.info("Hyperparameter impact analysis completed")
                logger.info(f"Correlation: {results['correlation']:.4f}")
            else:
                logger.warning("No data found for hyperparameter analysis")
        
        elif args.analysis_type == 'report':
            # Generate comprehensive report
            logger.info("Generating comprehensive analysis report...")
            report_path = analyzer.generate_report(args.output_dir)
            logger.info(f"Analysis report generated: {report_path}")
        
        logger.info(f"Analysis results saved to: {args.output_dir}")
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise

if __name__ == "__main__":
    main()
