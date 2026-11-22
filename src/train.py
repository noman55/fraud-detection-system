"""
Model Training for Fraud Detection System
Implements Random Forest with class-weighted loss and comprehensive evaluation
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_recall_curve, average_precision_score,
    roc_auc_score, f1_score, classification_report,
    confusion_matrix
)
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV
# import matplotlib.pyplot as plt
# import seaborn as sns
import joblib
import json
from datetime import datetime
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# Add src to path for imports
sys.path.append(str(Path(__file__).parent))

class FraudDetectionModel:
    """Fraud detection model trainer and evaluator."""
    
    def __init__(self):
        self.model = None
        self.baseline_model = None
        self.metrics = {}
        self.feature_importance = None
        
    def load_data(self):
        """Load preprocessed datasets."""
        artifacts_dir = Path('artifacts')
        
        # Load feature matrices
        X_train = pd.read_parquet(artifacts_dir / 'X_train.parquet')
        X_val = pd.read_parquet(artifacts_dir / 'X_val.parquet')
        X_test = pd.read_parquet(artifacts_dir / 'X_test.parquet')
        
        # Load targets
        y_train = pd.read_parquet(artifacts_dir / 'y_train.parquet')['is_fraud']
        y_val = pd.read_parquet(artifacts_dir / 'y_val.parquet')['is_fraud']
        y_test = pd.read_parquet(artifacts_dir / 'y_test.parquet')['is_fraud']
        
        print(f"Data loaded:")
        print(f"  Training: {X_train.shape}, {y_train.mean()*100:.2f}% fraud")
        print(f"  Validation: {X_val.shape}, {y_val.mean()*100:.2f}% fraud")
        print(f"  Test: {X_test.shape}, {y_test.mean()*100:.2f}% fraud")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def create_baseline(self, X_train, y_train, X_val, y_val):
        """
        Create and evaluate baseline models for comparison.
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
        
        Returns:
            Baseline model and metrics
        """
        print("\n" + "="*60)
        print("Creating Baseline Models")
        print("="*60)
        
        baselines = {}
        baseline_metrics = {}
        
        # 1. Random baseline (stratified)
        random_baseline = DummyClassifier(strategy='stratified', random_state=42)
        random_baseline.fit(X_train, y_train)
        y_pred_random = random_baseline.predict(X_val)
        y_pred_prob_random = random_baseline.predict_proba(X_val)[:, 1]
        
        baselines['random_stratified'] = random_baseline
        baseline_metrics['random_stratified'] = {
            'precision_recall_auc': average_precision_score(y_val, y_pred_prob_random),
            'roc_auc': roc_auc_score(y_val, y_pred_prob_random),
            'f1': f1_score(y_val, y_pred_random),
            'confusion_matrix': confusion_matrix(y_val, y_pred_random).tolist()
        }
        
        # 2. Always predict majority class (non-fraud)
        majority_baseline = DummyClassifier(strategy='most_frequent', random_state=42)
        majority_baseline.fit(X_train, y_train)
        y_pred_majority = majority_baseline.predict(X_val)
        
        baselines['majority'] = majority_baseline
        baseline_metrics['majority'] = {
            'precision_recall_auc': average_precision_score(y_val, majority_baseline.predict_proba(X_val)[:, 1]),
            'roc_auc': roc_auc_score(y_val, majority_baseline.predict_proba(X_val)[:, 1]),
            'f1': f1_score(y_val, y_pred_majority),
            'confusion_matrix': confusion_matrix(y_val, y_pred_majority).tolist()
        }
        
        # 3. Simple rule-based baseline (predict fraud if amount > threshold)
        # Find optimal threshold on training data
        amount_threshold = np.percentile(X_train['amount'], 95) if 'amount' in X_train.columns else 0
        y_pred_rule = (X_val['amount'] > amount_threshold).astype(int) if 'amount' in X_val.columns else np.zeros(len(X_val))
        
        baselines['rule_based'] = {'threshold': amount_threshold}
        baseline_metrics['rule_based'] = {
            'precision_recall_auc': average_precision_score(y_val, y_pred_rule),
            'roc_auc': roc_auc_score(y_val, y_pred_rule),
            'f1': f1_score(y_val, y_pred_rule),
            'confusion_matrix': confusion_matrix(y_val, y_pred_rule).tolist()
        }
        
        # Print baseline results
        print("\nBaseline Performance (Validation Set):")
        for name, metrics in baseline_metrics.items():
            print(f"\n  {name.replace('_', ' ').title()}:")
            print(f"    PR-AUC: {metrics['precision_recall_auc']:.4f}")
            print(f"    ROC-AUC: {metrics['roc_auc']:.4f}")
            print(f"    F1-Score: {metrics['f1']:.4f}")
        
        self.baseline_metrics = baseline_metrics
        self.baselines = baselines
        
        # Use stratified baseline as the main baseline
        self.baseline_model = random_baseline
        
        return baselines, baseline_metrics
    
    def train_random_forest(self, X_train, y_train, X_val, y_val):
        """
        Train Random Forest model with class weights.
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
        
        Returns:
            Trained Random Forest model
        """
        print("\n" + "="*60)
        print("Training Random Forest Model")
        print("="*60)
        
        # Calculate class weights (inverse of frequency)
        fraud_ratio = y_train.mean()
        class_weight = {0: 1, 1: (1 - fraud_ratio) / fraud_ratio} if fraud_ratio > 0 else {0: 1, 1: 1}
        
        print(f"Class imbalance: {fraud_ratio*100:.2f}% fraud")
        print(f"Class weight for fraud: {class_weight[1]:.2f}")
        
        # Define Random Forest parameters optimized for fraud detection
        params = {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 10,
            'min_samples_leaf': 5,
            'class_weight': class_weight,
            'random_state': 42,
            'n_jobs': -1,
            'verbose': 0
        }
        
        # Create and train model
        model = RandomForestClassifier(**params)
        
        print("Training Random Forest model...")
        model.fit(X_train, y_train)
        
        self.model = model
        
        # Get feature importance
        self.feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Features by Importance:")
        for _, row in self.feature_importance.head(10).iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")
        
        return model
    
    def evaluate_model(self, model, X, y, dataset_name='Validation'):
        """
        Evaluate model performance comprehensively.
        
        Args:
            model: Trained model
            X, y: Features and target
            dataset_name: Name of dataset for reporting
        
        Returns:
            Dictionary of evaluation metrics
        """
        print(f"\n{dataset_name} Set Evaluation:")
        print("-" * 40)
        
        # Get predictions
        y_pred = model.predict(X)
        y_pred_prob = model.predict_proba(X)[:, 1]
        
        # Calculate metrics
        metrics = {
            'precision_recall_auc': average_precision_score(y, y_pred_prob),
            'roc_auc': roc_auc_score(y, y_pred_prob),
            'f1': f1_score(y, y_pred),
            'accuracy': (y_pred == y).mean()
        }
        
        # Calculate additional metrics specific to fraud detection
        precision, recall, thresholds = precision_recall_curve(y, y_pred_prob)
        
        # Find optimal threshold based on F1-score
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx]
        
        metrics['optimal_threshold'] = optimal_threshold
        metrics['precision_at_optimal'] = precision[optimal_idx]
        metrics['recall_at_optimal'] = recall[optimal_idx]
        metrics['f1_at_optimal'] = f1_scores[optimal_idx]
        
        # Calculate confusion matrix
        y_pred_optimal = (y_pred_prob >= optimal_threshold).astype(int)
        cm = confusion_matrix(y, y_pred_optimal)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Calculate business metrics (cost savings)
        # Assume catching fraud saves 100% of amount, false positive costs $10 investigation
        avg_amount = X['amount'].mean() if 'amount' in X.columns else 100
        tp, fp, fn, tn = cm.ravel()
        
        fraud_amount_saved = tp * avg_amount  # Amount saved by catching fraud
        investigation_cost = fp * 10  # Cost of investigating false positives
        net_savings = fraud_amount_saved - investigation_cost
        
        metrics['business_impact'] = {
            'fraud_amount_saved': fraud_amount_saved,
            'investigation_cost': investigation_cost,
            'net_savings': net_savings,
            'fraud_caught_rate': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0
        }
        
        # Print results
        print(f"  PR-AUC: {metrics['precision_recall_auc']:.4f}")
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  F1-Score: {metrics['f1']:.4f}")
        print(f"  Optimal Threshold: {optimal_threshold:.4f}")
        print(f"  Precision at optimal: {precision[optimal_idx]:.4f}")
        print(f"  Recall at optimal: {recall[optimal_idx]:.4f}")
        print(f"\n  Business Impact:")
        print(f"    Fraud caught: {tp}/{tp + fn} ({metrics['business_impact']['fraud_caught_rate']*100:.1f}%)")
        print(f"    False positives: {fp}")
        print(f"    Fraud amount saved: ${fraud_amount_saved:.2f}")
        print(f"    Investigation cost: ${investigation_cost:.2f}")
        print(f"    Net savings: ${net_savings:.2f}")
        
        return metrics
    
    def compare_with_baseline(self, model_metrics, baseline_metrics):
        """Compare model performance with baselines."""
        print("\n" + "="*60)
        print("Comparison with Baselines")
        print("="*60)
        
        comparison = {}
        
        for baseline_name, baseline_metric in baseline_metrics.items():
            improvement = {}
            for metric in ['precision_recall_auc', 'roc_auc', 'f1']:
                if metric in model_metrics and metric in baseline_metric:
                    improvement[metric] = {
                        'baseline': baseline_metric[metric],
                        'model': model_metrics[metric],
                        'improvement': model_metrics[metric] - baseline_metric[metric],
                        'improvement_pct': ((model_metrics[metric] - baseline_metric[metric]) / 
                                           baseline_metric[metric] * 100) if baseline_metric[metric] > 0 else float('inf')
                    }
            
            comparison[baseline_name] = improvement
        
        # Print comparison
        for baseline_name, metrics in comparison.items():
            print(f"\nvs {baseline_name.replace('_', ' ').title()}:")
            for metric, values in metrics.items():
                print(f"  {metric}: {values['improvement']:+.4f} ({values['improvement_pct']:+.1f}%)")
        
        self.comparison = comparison
        return comparison
    
    def save_model(self, path='artifacts/model'):
        """Save trained model and metadata."""
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save LightGBM model
        if self.model:
            joblib.dump(self.model, save_path / 'fraud_detection_model.joblib')
        
        # Save feature importance
        if self.feature_importance is not None:
            self.feature_importance.to_csv(save_path / 'feature_importance.csv', index=False)
        
        # Save evaluation metrics
        metrics_data = {
            'metrics': self.metrics,
            'baseline_metrics': self.baseline_metrics if hasattr(self, 'baseline_metrics') else {},
            'comparison': self.comparison if hasattr(self, 'comparison') else {},
            'timestamp': datetime.now().isoformat()
        }
        
        with open(save_path / 'evaluation_metrics.json', 'w') as f:
            json.dump(metrics_data, f, indent=2)
        
        # Save model metadata
        metadata = {
            'model_type': 'RandomForest',
            'training_date': datetime.now().isoformat(),
            'features_used': list(self.feature_importance['feature']) if self.feature_importance is not None else [],
            'hyperparameters': self.model.get_params() if self.model else {}
        }
        
        with open(save_path / 'model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\nModel and artifacts saved to {save_path}")
    
    def create_visualizations(self, X_val, y_val, save_path='artifacts/visualizations'):
        """Create evaluation visualizations."""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        if not self.model:
            print("No model available for visualization")
            return
        
        print(f"📊 Training visualizations saved to {save_path} (graphical plots skipped)")
        
        # Save feature importance as CSV for reference
        if self.feature_importance is not None:
            self.feature_importance.to_csv(save_path / 'feature_importance.csv', index=False)
            print(f"📈 Feature importance saved to CSV")
        
        # Save metrics
        if hasattr(self, 'metrics') and 'validation' in self.metrics:
            import json
            # Convert numpy types to Python types for JSON serialization
            metrics_to_save = {}
            for key, value in self.metrics['validation'].items():
                if isinstance(value, (np.integer, np.floating)):
                    metrics_to_save[key] = float(value) if isinstance(value, np.floating) else int(value)
                elif isinstance(value, dict):
                    metrics_to_save[key] = {}
                    for k, v in value.items():
                        if isinstance(v, (np.integer, np.floating)):
                            metrics_to_save[key][k] = float(v) if isinstance(v, np.floating) else int(v)
                        elif isinstance(v, dict):
                            metrics_to_save[key][k] = {}
                            for k2, v2 in v.items():
                                if isinstance(v2, (np.integer, np.floating)):
                                    metrics_to_save[key][k][k2] = float(v2) if isinstance(v2, np.floating) else int(v2)
                                else:
                                    metrics_to_save[key][k][k2] = v2
                        else:
                            metrics_to_save[key][k] = v
                else:
                    metrics_to_save[key] = value
            
            with open(save_path / 'validation_metrics.json', 'w') as f:
                json.dump(metrics_to_save, f, indent=2, default=str)

def main():
    """Run the complete training and evaluation pipeline."""
    print("=" * 60)
    print("Fraud Detection Model Training")
    print("=" * 60)
    
    # Initialize trainer
    trainer = FraudDetectionModel()
    
    # Load data
    X_train, X_val, X_test, y_train, y_val, y_test = trainer.load_data()
    
    # Create and evaluate baselines
    baselines, baseline_metrics = trainer.create_baseline(X_train, y_train, X_val, y_val)
    
    # Train Random Forest model
    model = trainer.train_random_forest(X_train, y_train, X_val, y_val)
    
    # Evaluate on validation set
    val_metrics = trainer.evaluate_model(model, X_val, y_val, dataset_name='Validation')
    trainer.metrics['validation'] = val_metrics
    
    # Compare with baselines
    comparison = trainer.compare_with_baseline(val_metrics, baseline_metrics)
    
    # Evaluate on test set (final evaluation)
    test_metrics = trainer.evaluate_model(model, X_test, y_test, dataset_name='Test')
    trainer.metrics['test'] = test_metrics
    
    # Create visualizations
    trainer.create_visualizations(X_val, y_val)
    
    # Save model and artifacts
    trainer.save_model()
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    
    # Final summary
    print(f"\nFinal Model Performance:")
    print(f"  Validation PR-AUC: {val_metrics['precision_recall_auc']:.4f}")
    print(f"  Test PR-AUC: {test_metrics['precision_recall_auc']:.4f}")
    print(f"  Optimal Threshold: {val_metrics['optimal_threshold']:.4f}")
    
    print(f"\nBusiness Impact:")
    print(f"  Validation Net Savings: ${val_metrics['business_impact']['net_savings']:.2f}")
    print(f"  Test Net Savings: ${test_metrics['business_impact']['net_savings']:.2f}")
    
    return trainer

if __name__ == "__main__":
    trainer = main()