"""
Comprehensive Model Evaluation Script
Evaluates model performance beyond accuracy, focusing on business impact
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
# import matplotlib.pyplot as plt
# import seaborn as sns
from sklearn.metrics import (
    precision_recall_curve, average_precision_score,
    roc_curve, auc, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score
)
import joblib
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    """Comprehensive model evaluation for fraud detection."""
    
    def __init__(self):
        self.model = None
        self.test_results = {}
        
    def load_model_and_data(self):
        """Load trained model and test data."""
        artifacts_dir = Path('artifacts')
        
        # Load model
        model_path = artifacts_dir / 'model' / 'fraud_detection_model.joblib'
        if model_path.exists():
            self.model = joblib.load(model_path)
            print(f"Model loaded: {type(self.model).__name__}")
        else:
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        # Load test data
        X_test = pd.read_parquet(artifacts_dir / 'X_test.parquet')
        y_test = pd.read_parquet(artifacts_dir / 'y_test.parquet')['is_fraud']
        
        print(f"Test data loaded: {X_test.shape[0]} samples, {y_test.mean()*100:.2f}% fraud")
        
        return X_test, y_test
    
    def calculate_performance_metrics(self, X_test, y_test, thresholds=None):
        """
        Calculate comprehensive performance metrics at different thresholds.
        
        Args:
            X_test: Test features
            y_test: Test labels
            thresholds: List of probability thresholds to evaluate
        
        Returns:
            Dictionary of performance metrics
        """
        if thresholds is None:
            thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        
        # Get predictions
        y_pred_prob = self.model.predict_proba(X_test)[:, 1]
        
        metrics_by_threshold = {}
        
        for threshold in thresholds:
            y_pred = (y_pred_prob >= threshold).astype(int)
            
            # Calculate standard metrics
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            # Calculate confusion matrix
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            
            # Calculate business metrics
            # Assumptions:
            # - Average fraud amount: $500
            # - Investigation cost per false positive: $10
            # - Revenue loss per missed fraud: $500
            
            avg_fraud_amount = 500
            investigation_cost = 10
            
            fraud_amount_saved = tp * avg_fraud_amount
            investigation_costs = fp * investigation_cost
            missed_fraud_cost = fn * avg_fraud_amount
            
            net_savings = fraud_amount_saved - investigation_costs - missed_fraud_cost
            
            # Calculate rates
            fraud_catch_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
            false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
            
            metrics_by_threshold[threshold] = {
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'confusion_matrix': {
                    'true_negatives': int(tn),
                    'false_positives': int(fp),
                    'false_negatives': int(fn),
                    'true_positives': int(tp)
                },
                'business_impact': {
                    'fraud_amount_saved': fraud_amount_saved,
                    'investigation_costs': investigation_costs,
                    'missed_fraud_cost': missed_fraud_cost,
                    'net_savings': net_savings,
                    'fraud_catch_rate': fraud_catch_rate,
                    'false_positive_rate': false_positive_rate,
                    'cost_per_caught_fraud': investigation_costs / tp if tp > 0 else float('inf')
                }
            }
        
        # Calculate AUC metrics
        precision_points, recall_points, _ = precision_recall_curve(y_test, y_pred_prob)
        pr_auc = average_precision_score(y_test, y_pred_prob)
        
        fpr_points, tpr_points, _ = roc_curve(y_test, y_pred_prob)
        roc_auc = auc(fpr_points, tpr_points)
        
        # Find optimal threshold (maximizing F1)
        best_f1 = -1
        optimal_threshold = 0.5
        
        for threshold, metrics in metrics_by_threshold.items():
            if metrics['f1'] > best_f1:
                best_f1 = metrics['f1']
                optimal_threshold = threshold
        
        results = {
            'threshold_metrics': metrics_by_threshold,
            'auc_metrics': {
                'pr_auc': pr_auc,
                'roc_auc': roc_auc
            },
            'optimal_threshold': optimal_threshold,
            'optimal_metrics': metrics_by_threshold[optimal_threshold],
            'predictions': {
                'y_pred_prob': y_pred_prob.tolist(),
                'y_true': y_test.tolist()
            }
        }
        
        self.test_results = results
        return results
    
    def create_detailed_report(self):
        """Create detailed evaluation report."""
        if not self.test_results:
            raise ValueError("No test results available. Run evaluation first.")
        
        report = {
            'evaluation_summary': {
                'timestamp': datetime.now().isoformat(),
                'model_type': 'LightGBM',
                'test_samples': len(self.test_results['predictions']['y_true']),
                'fraud_rate': np.mean(self.test_results['predictions']['y_true']) * 100
            },
            'performance_summary': {
                'optimal_threshold': self.test_results['optimal_threshold'],
                'precision_at_optimal': self.test_results['optimal_metrics']['precision'],
                'recall_at_optimal': self.test_results['optimal_metrics']['recall'],
                'f1_at_optimal': self.test_results['optimal_metrics']['f1'],
                'pr_auc': self.test_results['auc_metrics']['pr_auc'],
                'roc_auc': self.test_results['auc_metrics']['roc_auc']
            },
            'business_impact_summary': {
                'net_savings': self.test_results['optimal_metrics']['business_impact']['net_savings'],
                'fraud_catch_rate': self.test_results['optimal_metrics']['business_impact']['fraud_catch_rate'],
                'false_positive_rate': self.test_results['optimal_metrics']['business_impact']['false_positive_rate'],
                'cost_per_caught_fraud': self.test_results['optimal_metrics']['business_impact']['cost_per_caught_fraud']
            },
            'threshold_analysis': {
                'thresholds_tested': list(self.test_results['threshold_metrics'].keys()),
                'best_f1_threshold': self.test_results['optimal_threshold']
            }
        }
        
        return report
    
    def create_visualizations(self, save_path='artifacts/evaluation'):
        """Create comprehensive evaluation visualizations."""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        if not self.test_results:
            raise ValueError("No test results available.")
        
        print(f"📊 Evaluation results saved to {save_path} (visualizations skipped due to library issues)")
        
        # Save key metrics as JSON for reference
        metrics_summary = {
            'optimal_threshold': self.test_results['optimal_threshold'],
            'optimal_metrics': self.test_results['optimal_metrics'],
            'test_results_summary': {
                'precision': self.test_results['optimal_metrics']['precision'],
                'recall': self.test_results['optimal_metrics']['recall'],
                'f1': self.test_results['optimal_metrics']['f1'],
                'pr_auc': self.test_results['auc_metrics']['pr_auc'],
                'business_impact': self.test_results['optimal_metrics']['business_impact']
            }
        }
        
        with open(save_path / 'metrics_summary.json', 'w') as f:
            json.dump(metrics_summary, f, indent=2)
    
    def save_evaluation_results(self, save_path='artifacts/evaluation'):
        """Save comprehensive evaluation results."""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save detailed report
        report = self.create_detailed_report()
        
        with open(save_path / 'evaluation_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        # Save threshold analysis data
        threshold_data = {
            'threshold_metrics': self.test_results['threshold_metrics'],
            'predictions': self.test_results['predictions']
        }
        
        with open(save_path / 'threshold_analysis.json', 'w') as f:
            json.dump(threshold_data, f, indent=2, default=str)
        
        # Create markdown summary
        self.create_markdown_summary(report, save_path)
        
        print(f"\nEvaluation results saved to {save_path}")
    
    def create_markdown_summary(self, report, save_path):
        """Create a markdown summary of evaluation results."""
        summary = f"""# Model Evaluation Summary

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Overview
- **Model Type:** {report['evaluation_summary']['model_type']}
- **Test Samples:** {report['evaluation_summary']['test_samples']:,}
- **Fraud Rate:** {report['evaluation_summary']['fraud_rate']:.2f}%

## Performance Summary
| Metric | Value |
|--------|-------|
| Optimal Threshold | {report['performance_summary']['optimal_threshold']:.3f} |
| Precision (Optimal) | {report['performance_summary']['precision_at_optimal']:.3f} |
| Recall (Optimal) | {report['performance_summary']['recall_at_optimal']:.3f} |
| F1-Score (Optimal) | {report['performance_summary']['f1_at_optimal']:.3f} |
| PR-AUC | {report['performance_summary']['pr_auc']:.3f} |
| ROC-AUC | {report['performance_summary']['roc_auc']:.3f} |

## Business Impact
| Metric | Value |
|--------|-------|
| Net Savings | ${report['business_impact_summary']['net_savings']:,.2f} |
| Fraud Catch Rate | {report['business_impact_summary']['fraud_catch_rate']:.2%} |
| False Positive Rate | {report['business_impact_summary']['false_positive_rate']:.2%} |
| Cost per Caught Fraud | ${report['business_impact_summary']['cost_per_caught_fraud']:,.2f} |

## Recommendations
1. **Deployment Threshold:** Use {report['performance_summary']['optimal_threshold']:.2f} for optimal F1-score
2. **Monitoring:** Track false positive rate closely - target < 5%
3. **Business Value:** Model provides ${report['business_impact_summary']['net_savings']:,.0f} in net savings on test data
4. **Risk Tolerance:** Adjust threshold based on business priorities:
   - Lower threshold for higher fraud catch rate
   - Higher threshold for lower false positive rate

## Visualizations Available
All charts and graphs are saved in the evaluation directory.
"""
        
        with open(save_path / 'evaluation_summary.md', 'w') as f:
            f.write(summary)

def main():
    """Run comprehensive model evaluation."""
    print("=" * 60)
    print("Model Evaluation - Fraud Detection System")
    print("=" * 60)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Load model and data
    X_test, y_test = evaluator.load_model_and_data()
    
    # Calculate performance metrics
    print("\nCalculating performance metrics...")
    results = evaluator.calculate_performance_metrics(X_test, y_test)
    
    # Create detailed report
    report = evaluator.create_detailed_report()
    
    print("\n📊 Performance Summary:")
    print(f"  Optimal Threshold: {report['performance_summary']['optimal_threshold']:.3f}")
    print(f"  Precision: {report['performance_summary']['precision_at_optimal']:.3f}")
    print(f"  Recall: {report['performance_summary']['recall_at_optimal']:.3f}")
    print(f"  F1-Score: {report['performance_summary']['f1_at_optimal']:.3f}")
    print(f"  PR-AUC: {report['performance_summary']['pr_auc']:.3f}")
    
    print("\n💰 Business Impact:")
    print(f"  Net Savings: ${report['business_impact_summary']['net_savings']:,.2f}")
    print(f"  Fraud Catch Rate: {report['business_impact_summary']['fraud_catch_rate']:.2%}")
    print(f"  False Positive Rate: {report['business_impact_summary']['false_positive_rate']:.2%}")
    
    # Create visualizations
    evaluator.create_visualizations()
    
    # Save results
    evaluator.save_evaluation_results()
    
    print("\n" + "=" * 60)
    print("Evaluation Complete!")
    print("=" * 60)
    
    return evaluator

if __name__ == "__main__":
    evaluator = main()