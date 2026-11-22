"""
Data Pipeline for Fraud Detection System
Leakage-free preprocessing with strict temporal splits
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib
import json
from datetime import datetime
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class FraudDataPipeline:
    """Pipeline for loading and preprocessing financial transaction data."""
    
    def __init__(self, data_path=None):
        """
        Initialize the data pipeline.
        
        Args:
            data_path: Path to transaction data CSV file
        """
        self.data_path = data_path or Path("data/transactions.csv")
        self.features = None
        self.target = 'is_fraud'
        
        # Metadata for feature types
        self.numerical_features = [
            'amount', 'balance_before', 'balance_after',
            'transaction_hour', 'transaction_day', 'transaction_month',
            'customer_age', 'account_age_days', 'avg_transaction_amount_7d',
            'transaction_count_1h', 'transaction_count_24h'
        ]
        
        self.categorical_features = [
            'transaction_type', 'merchant_category', 'country',
            'device_type', 'payment_method'
        ]
        
        self.datetime_features = ['transaction_timestamp']
        
        # Preprocessing pipelines
        self.preprocessor = None
        self.label_encoders = {}
        
    def generate_synthetic_data(self, n_samples=50000, fraud_ratio=0.01):
        """
        Generate synthetic transaction data for demonstration.
        In a real project, this would load actual transaction data.
        
        Args:
            n_samples: Number of transactions to generate
            fraud_ratio: Proportion of fraudulent transactions (default 1%)
        """
        np.random.seed(42)
        
        # Generate timestamps over 90 days
        end_date = datetime.now()
        start_date = end_date - pd.Timedelta(days=90)
        timestamps = pd.date_range(start=start_date, end=end_date, periods=n_samples)
        
        # Feature generation with realistic patterns
        data = {
            'transaction_id': [f'txn_{i:06d}' for i in range(n_samples)],
            'transaction_timestamp': timestamps,
            'amount': np.random.exponential(scale=100, size=n_samples).round(2),
            'transaction_type': np.random.choice(['purchase', 'transfer', 'withdrawal', 'payment'], 
                                                size=n_samples, p=[0.6, 0.2, 0.15, 0.05]),
            'merchant_category': np.random.choice(['retail', 'travel', 'entertainment', 'utilities', 'other'],
                                                 size=n_samples, p=[0.4, 0.2, 0.15, 0.15, 0.1]),
            'customer_id': [f'cust_{np.random.randint(1000, 9999):04d}' for _ in range(n_samples)],
            'customer_age': np.random.normal(35, 10, n_samples).clip(18, 80),
            'account_age_days': np.random.exponential(scale=365, size=n_samples).clip(1, 3650),
            'country': np.random.choice(['US', 'UK', 'CA', 'AU', 'DE'], size=n_samples, p=[0.5, 0.2, 0.1, 0.1, 0.1]),
            'device_type': np.random.choice(['mobile', 'desktop', 'tablet'], size=n_samples, p=[0.6, 0.3, 0.1]),
            'payment_method': np.random.choice(['credit_card', 'debit_card', 'bank_transfer'], 
                                              size=n_samples, p=[0.5, 0.3, 0.2]),
            'balance_before': np.random.normal(5000, 2000, n_samples).clip(0, None),
            'balance_after': np.zeros(n_samples)  # Will be calculated
        }
        
        df = pd.DataFrame(data)
        
        # Calculate balance after
        df['balance_after'] = df['balance_before'] - df['amount']
        df.loc[df['amount'] < 0, 'balance_after'] = df['balance_before'] - df['amount']
        
        # Generate time-based features
        df['transaction_hour'] = df['transaction_timestamp'].dt.hour
        df['transaction_day'] = df['transaction_timestamp'].dt.day
        df['transaction_month'] = df['transaction_timestamp'].dt.month
        
        # Generate behavioral features
        # Simulate transaction patterns
        df['transaction_count_1h'] = np.random.poisson(0.5, n_samples)
        df['transaction_count_24h'] = np.random.poisson(5, n_samples)
        df['avg_transaction_amount_7d'] = np.random.exponential(scale=80, size=n_samples).round(2)
        
        # Generate fraud label based on patterns
        # Fraud probability increases with:
        # 1. Large amounts
        # 2. Unusual transaction types
        # 3. Foreign countries
        # 4. Late night transactions
        # 5. Multiple transactions in short time
        
        fraud_probability = (
            df['amount'].rank(pct=True) * 0.3 +  # Large amounts
            (df['transaction_type'].isin(['transfer', 'withdrawal'])).astype(int) * 0.2 +
            (df['country'] != 'US').astype(int) * 0.2 +
            ((df['transaction_hour'] >= 0) & (df['transaction_hour'] <= 4)).astype(int) * 0.1 +
            (df['transaction_count_1h'] > 3).astype(int) * 0.2
        )
        
        # Normalize and convert to binary fraud labels
        fraud_probability = (fraud_probability - fraud_probability.min()) / \
                           (fraud_probability.max() - fraud_probability.min())
        
        fraud_threshold = np.percentile(fraud_probability, 100 * (1 - fraud_ratio))
        df['is_fraud'] = (fraud_probability >= fraud_threshold).astype(int)
        
        # Add noise to make it more realistic
        noise = np.random.binomial(1, 0.05, n_samples)
        df['is_fraud'] = df['is_fraud'] ^ noise  # XOR to flip some labels
        
        print(f"Generated {len(df)} transactions with {df['is_fraud'].sum()} fraudulent ones "
              f"({df['is_fraud'].mean()*100:.2f}%)")
        
        return df
    
    def load_data(self):
        """
        Load transaction data. Generates synthetic data if file doesn't exist.
        
        Returns:
            DataFrame with transaction data
        """
        if Path(self.data_path).exists():
            print(f"Loading data from {self.data_path}")
            df = pd.read_csv(self.data_path, parse_dates=['transaction_timestamp'])
        else:
            print(f"Data file not found at {self.data_path}. Generating synthetic data...")
            df = self.generate_synthetic_data(n_samples=50000)
            # Save generated data for consistency
            df.to_csv(self.data_path, index=False)
            print(f"Saved synthetic data to {self.data_path}")
        
        return df
    
    def create_temporal_split(self, df, time_col='transaction_timestamp', 
                             train_ratio=0.6, val_ratio=0.2):
        """
        Create temporal train/validation/test splits to prevent look-ahead bias.
        
        Args:
            df: DataFrame with transaction data
            time_col: Name of timestamp column
            train_ratio: Proportion for training
            val_ratio: Proportion for validation (test gets remainder)
        
        Returns:
            train_df, val_df, test_df
        """
        # Sort by time
        df_sorted = df.sort_values(time_col).reset_index(drop=True)
        
        # Calculate split indices
        n_samples = len(df_sorted)
        train_end = int(n_samples * train_ratio)
        val_end = train_end + int(n_samples * val_ratio)
        
        # Create splits
        train_df = df_sorted.iloc[:train_end].copy()
        val_df = df_sorted.iloc[train_end:val_end].copy()
        test_df = df_sorted.iloc[val_end:].copy()
        
        print(f"Temporal split:")
        print(f"  Training: {len(train_df)} samples ({train_df[time_col].min()} to {train_df[time_col].max()})")
        print(f"  Validation: {len(val_df)} samples ({val_df[time_col].min()} to {val_df[time_col].max()})")
        print(f"  Test: {len(test_df)} samples ({test_df[time_col].min()} to {test_df[time_col].max()})")
        
        # Check fraud distribution
        print(f"\nFraud distribution:")
        for name, data in [('Training', train_df), ('Validation', val_df), ('Test', test_df)]:
            fraud_rate = data['is_fraud'].mean()
            print(f"  {name}: {data['is_fraud'].sum()} frauds ({fraud_rate*100:.2f}%)")
        
        return train_df, val_df, test_df
    
    def build_preprocessing_pipeline(self, train_df):
        """
        Build preprocessing pipeline using only training data.
        
        Args:
            train_df: Training dataframe to fit transformers on
        
        Returns:
            Preprocessing pipeline
        """
        # Create encoders for categorical features
        for col in self.categorical_features:
            if col in train_df.columns:
                le = LabelEncoder()
                le.fit(train_df[col].astype(str).fillna('missing'))
                self.label_encoders[col] = le
        
        # Define preprocessing steps
        numerical_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('encoder', LabelEncoder())
        ])
        
        # Create column transformer
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.numerical_features),
            ],
            remainder='drop'  # We'll handle categoricals separately to avoid one-hot explosion
        )
        
        # Fit on training data only
        preprocessor.fit(train_df)
        
        self.preprocessor = preprocessor
        return preprocessor
    
    def preprocess_data(self, df, is_training=False):
        """
        Preprocess dataframe with leakage-free transformations.
        
        Args:
            df: Input dataframe
            is_training: Whether this is training data (fit transformers)
        
        Returns:
            Processed features and target
        """
        df_processed = df.copy()
        
        # Encode categorical features
        for col in self.categorical_features:
            if col in df_processed.columns:
                if col in self.label_encoders:
                    # Use fitted encoder (for validation/test)
                    df_processed[col] = self.label_encoders[col].transform(
                        df_processed[col].astype(str).fillna('missing')
                    )
                elif is_training:
                    # Fit new encoder (for training)
                    le = LabelEncoder()
                    df_processed[col] = le.fit_transform(
                        df_processed[col].astype(str).fillna('missing')
                    )
                    self.label_encoders[col] = le
                else:
                    raise ValueError(f"Label encoder for {col} not fitted")
        
        # Extract features and target
        features = [f for f in self.numerical_features + self.categorical_features 
                   if f in df_processed.columns]
        
        X = df_processed[features]
        y = df_processed[self.target] if self.target in df_processed.columns else None
        
        # Apply numerical preprocessing if pipeline exists
        if self.preprocessor and len(self.numerical_features) > 0:
            numerical_features_processed = self.preprocessor.transform(df_processed)
            # Replace numerical features with processed ones
            for i, col in enumerate(self.numerical_features):
                if col in X.columns:
                    X[col] = numerical_features_processed[:, i]
        
        return X, y
    
    def save_pipeline(self, path='artifacts/data_pipeline'):
        """Save preprocessing pipeline and encoders."""
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save preprocessor
        if self.preprocessor:
            joblib.dump(self.preprocessor, save_path / 'preprocessor.joblib')
        
        # Save label encoders
        with open(save_path / 'label_encoders.json', 'w') as f:
            encoders_data = {}
            for col, encoder in self.label_encoders.items():
                encoders_data[col] = {
                    'classes': encoder.classes_.tolist(),
                    'type': 'LabelEncoder'
                }
            json.dump(encoders_data, f, indent=2)
        
        # Save feature metadata
        metadata = {
            'numerical_features': self.numerical_features,
            'categorical_features': self.categorical_features,
            'target': self.target
        }
        with open(save_path / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Saved data pipeline to {save_path}")
    
    def load_pipeline(self, path='artifacts/data_pipeline'):
        """Load preprocessing pipeline and encoders."""
        save_path = Path(path)
        
        # Load preprocessor
        preprocessor_path = save_path / 'preprocessor.joblib'
        if preprocessor_path.exists():
            self.preprocessor = joblib.load(preprocessor_path)
        
        # Load label encoders
        encoders_path = save_path / 'label_encoders.json'
        if encoders_path.exists():
            with open(encoders_path, 'r') as f:
                encoders_data = json.load(f)
            
            from sklearn.preprocessing import LabelEncoder
            self.label_encoders = {}
            for col, data in encoders_data.items():
                le = LabelEncoder()
                le.classes_ = np.array(data['classes'])
                self.label_encoders[col] = le
        
        # Load metadata
        metadata_path = save_path / 'metadata.json'
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            self.numerical_features = metadata.get('numerical_features', [])
            self.categorical_features = metadata.get('categorical_features', [])
            self.target = metadata.get('target', 'is_fraud')
        
        print(f"Loaded data pipeline from {save_path}")

def main():
    """Run the complete data pipeline."""
    print("=" * 60)
    print("Data Pipeline for Fraud Detection System")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = FraudDataPipeline()
    
    # Load data
    df = pipeline.load_data()
    
    # Create temporal splits (strictly ordered by time)
    train_df, val_df, test_df = pipeline.create_temporal_split(df)
    
    # Build preprocessing pipeline using training data only
    print("\nBuilding preprocessing pipeline on training data...")
    pipeline.build_preprocessing_pipeline(train_df)
    
    # Preprocess datasets
    print("\nPreprocessing datasets...")
    X_train, y_train = pipeline.preprocess_data(train_df, is_training=True)
    X_val, y_val = pipeline.preprocess_data(val_df, is_training=False)
    X_test, y_test = pipeline.preprocess_data(test_df, is_training=False)
    
    print(f"\nFeature matrix shapes:")
    print(f"  Training: {X_train.shape}")
    print(f"  Validation: {X_val.shape}")
    print(f"  Test: {X_test.shape}")
    
    print(f"\nTarget shapes:")
    print(f"  Training: {y_train.shape} ({y_train.mean()*100:.2f}% fraud)")
    print(f"  Validation: {y_val.shape} ({y_val.mean()*100:.2f}% fraud)")
    print(f"  Test: {y_test.shape} ({y_test.mean()*100:.2f}% fraud)")
    
    # Save pipeline artifacts
    pipeline.save_pipeline()
    
    # Save processed datasets
    artifacts_dir = Path('artifacts')
    artifacts_dir.mkdir(exist_ok=True)
    
    # Save as parquet for efficient storage
    X_train.to_parquet(artifacts_dir / 'X_train.parquet')
    X_val.to_parquet(artifacts_dir / 'X_val.parquet')
    X_test.to_parquet(artifacts_dir / 'X_test.parquet')
    
    y_train.to_frame().to_parquet(artifacts_dir / 'y_train.parquet')
    y_val.to_frame().to_parquet(artifacts_dir / 'y_val.parquet')
    y_test.to_frame().to_parquet(artifacts_dir / 'y_test.parquet')
    
    print(f"\nProcessing complete. All artifacts saved to {artifacts_dir}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = main()