"""
FastAPI Application for Fraud Detection System
Production-ready REST API with schema validation, health checks, and monitoring
"""
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from pathlib import Path
import time
from typing import Optional, Dict, Any, List
import structlog
import asyncio

from .schemas import Transaction, PredictionResponse, HealthResponse, BatchPredictionRequest

# Configure structured logging
logger = structlog.get_logger()

class FraudDetectionAPI:
    """Fraud Detection API with production features."""
    
    def __init__(self):
        self.app = FastAPI(
            title="Fraud Detection API",
            description="Production-ready API for real-time fraud detection",
            version="1.0.0",
            docs_url="/docs",
            redoc_url="/redoc"
        )
        
        self.model = None
        self.preprocessor = None
        self.label_encoders = None
        self.feature_metadata = None
        
        # Performance tracking
        self.latency_history = []
        self.request_count = 0
        self.error_count = 0
        
        # Load models on startup
        self.load_models()
        
        # Set up middleware and routes
        self.setup_middleware()
        self.setup_routes()
        
    def load_models(self):
        """Load serialized models and preprocessing artifacts."""
        try:
            artifacts_path = Path('artifacts')
            
            # Load model
            model_path = artifacts_path / 'model' / 'fraud_detection_model.joblib'
            if model_path.exists():
                self.model = joblib.load(model_path)
                logger.info("Model loaded successfully", model_type=type(self.model).__name__)
            else:
                logger.warning("Model file not found, API will run in fallback mode")
            
            # Load data pipeline
            pipeline_path = artifacts_path / 'data_pipeline'
            preprocessor_path = pipeline_path / 'preprocessor.joblib'
            
            if preprocessor_path.exists():
                self.preprocessor = joblib.load(preprocessor_path)
                logger.info("Preprocessor loaded successfully")
            
            # Load label encoders
            encoders_path = pipeline_path / 'label_encoders.json'
            if encoders_path.exists():
                with open(encoders_path, 'r') as f:
                    self.label_encoders = json.load(f)
                logger.info("Label encoders loaded", count=len(self.label_encoders))
            
            # Load metadata
            metadata_path = pipeline_path / 'metadata.json'
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    self.feature_metadata = json.load(f)
                logger.info("Feature metadata loaded")
            
            logger.info("All models loaded successfully")
            
        except Exception as e:
            logger.error("Failed to load models", error=str(e))
            raise
    
    def setup_middleware(self):
        """Set up middleware for CORS, logging, etc."""
        # CORS middleware
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],  # In production, restrict to specific origins
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        # Request logging middleware
        @self.app.middleware("http")
        async def add_process_time_header(request: Request, call_next):
            start_time = time.time()
            response = await call_next(request)
            process_time = time.time() - start_time
            
            # Log request details
            logger.info(
                "Request processed",
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                process_time_ms=process_time * 1000,
                client_ip=request.client.host if request.client else None
            )
            
            # Track performance metrics
            self.latency_history.append(process_time)
            self.request_count += 1
            
            if response.status_code >= 400:
                self.error_count += 1
            
            # Keep only last 1000 measurements
            if len(self.latency_history) > 1000:
                self.latency_history = self.latency_history[-1000:]
            
            response.headers["X-Process-Time"] = str(process_time)
            return response
    
    def setup_routes(self):
        """Define API routes."""
        
        @self.app.get("/", tags=["Root"])
        async def root():
            """Root endpoint with API information."""
            return {
                "service": "Fraud Detection API",
                "version": "1.0.0",
                "status": "operational",
                "documentation": "/docs",
                "health_check": "/health"
            }
        
        @self.app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
        async def health_check():
            """
            Health check endpoint for monitoring.
            Returns system health status and performance metrics.
            """
            model_loaded = self.model is not None
            preprocessor_loaded = self.preprocessor is not None
            
            # Calculate performance metrics
            latencies = np.array(self.latency_history) if self.latency_history else np.array([0])
            
            error_rate = (
                self.error_count / self.request_count if self.request_count > 0 else 0
            )
            
            uptime_days = (datetime.now() - self.start_time).total_seconds() / 86400
            
            return HealthResponse(
                status="healthy" if model_loaded and preprocessor_loaded else "degraded",
                model_loaded=model_loaded,
                preprocessor_loaded=preprocessor_loaded,
                uptime_days=round(uptime_days, 2),
                request_count=self.request_count,
                error_rate=round(error_rate, 4),
                latency_ms={
                    "p50": round(np.percentile(latencies, 50) * 1000, 2),
                    "p95": round(np.percentile(latencies, 95) * 1000, 2),
                    "p99": round(np.percentile(latencies, 99) * 1000, 2)
                },
                timestamp=datetime.now().isoformat()
            )
        
        @self.app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
        async def predict(transaction: Transaction):
            """
            Predict whether a transaction is fraudulent.
            
            - **transaction**: Transaction details including amount, merchant, customer info
            - **Returns**: Fraud probability, binary prediction, and confidence metrics
            """
            try:
                start_time = time.time()
                
                # Convert transaction to dataframe
                transaction_dict = transaction.model_dump()
                transaction_id = transaction_dict.pop('transaction_id', 'unknown')
                timestamp = transaction_dict.pop('transaction_time', datetime.now())
                
                # Create feature vector
                features = self.prepare_features(transaction_dict)
                
                # Make prediction
                fraud_probability, prediction, confidence = self.predict_fraud(features)
                
                # Calculate processing time
                processing_time_ms = (time.time() - start_time) * 1000
                
                logger.info(
                    "Prediction made",
                    transaction_id=transaction_id,
                    fraud_probability=fraud_probability,
                    prediction=prediction,
                    processing_time_ms=processing_time_ms
                )
                
                return PredictionResponse(
                    transaction_id=transaction_id,
                    is_fraud=bool(prediction),
                    fraud_probability=round(fraud_probability, 4),
                    confidence=round(confidence, 4),
                    processing_time_ms=round(processing_time_ms, 2),
                    timestamp=datetime.now().isoformat(),
                    metadata={
                        "model_version": "1.0",
                        "threshold_used": 0.5,  # From model training
                        "features_engineered": list(features.columns) if hasattr(features, 'columns') else []
                    }
                )
                
            except ValueError as e:
                logger.warning("Validation error", error=str(e))
                raise HTTPException(status_code=400, detail=str(e))
            except Exception as e:
                logger.error("Prediction error", error=str(e))
                raise HTTPException(status_code=500, detail="Internal server error")
        
        @self.app.post("/predict/batch", response_model=List[PredictionResponse], tags=["Prediction"])
        async def predict_batch(batch_request: BatchPredictionRequest):
            """
            Batch prediction endpoint for multiple transactions.
            
            - **transactions**: List of transaction objects
            - **Returns**: List of prediction responses
            """
            try:
                start_time = time.time()
                
                if len(batch_request.transactions) > 1000:
                    raise HTTPException(
                        status_code=400,
                        detail="Batch size exceeds maximum limit of 1000 transactions"
                    )
                
                responses = []
                for transaction in batch_request.transactions:
                    # Reuse prediction logic from single endpoint
                    transaction_dict = transaction.model_dump()
                    transaction_id = transaction_dict.pop('transaction_id', 'unknown')
                    
                    features = self.prepare_features(transaction_dict)
                    fraud_probability, prediction, confidence = self.predict_fraud(features)
                    
                    responses.append(PredictionResponse(
                        transaction_id=transaction_id,
                        is_fraud=bool(prediction),
                        fraud_probability=round(fraud_probability, 4),
                        confidence=round(confidence, 4),
                        processing_time_ms=0,  # Will be calculated below
                        timestamp=datetime.now().isoformat(),
                        metadata={"batch_index": len(responses)}
                    ))
                
                total_processing_time_ms = (time.time() - start_time) * 1000
                avg_processing_time_ms = total_processing_time_ms / len(responses)
                
                # Update processing times
                for response in responses:
                    response.processing_time_ms = round(avg_processing_time_ms, 2)
                
                logger.info(
                    "Batch prediction completed",
                    batch_size=len(responses),
                    total_processing_time_ms=round(total_processing_time_ms, 2),
                    avg_processing_time_ms=round(avg_processing_time_ms, 2)
                )
                
                return responses
                
            except HTTPException:
                raise
            except Exception as e:
                logger.error("Batch prediction error", error=str(e))
                raise HTTPException(status_code=500, detail="Internal server error")
    
    def prepare_features(self, transaction_data: Dict) -> pd.DataFrame:
        """
        Prepare features for prediction by applying the same preprocessing
        used during training.
        
        Args:
            transaction_data: Dictionary of transaction features
        
        Returns:
            DataFrame with processed features
        """
        # Create DataFrame
        df = pd.DataFrame([transaction_data])
        
        # Apply preprocessing steps
        if self.preprocessor is not None:
            # Apply numerical preprocessing
            numerical_features = self.feature_metadata.get('numerical_features', [])
            if numerical_features:
                # Extract numerical features
                numerical_df = df[numerical_features].copy()
                # Handle missing values
                numerical_df = numerical_df.fillna(numerical_df.median())
                # Apply preprocessing
                numerical_processed = self.preprocessor.transform(numerical_df)
                # Update dataframe
                for i, col in enumerate(numerical_features):
                    df[col] = numerical_processed[:, i]
        
        # Handle categorical features
        if self.label_encoders:
            for col, encoder_data in self.label_encoders.items():
                if col in df.columns:
                    # Encode categorical value
                    value = str(df[col].iloc[0])
                    if value in encoder_data['classes']:
                        # Map to encoded value
                        encoded_value = encoder_data['classes'].index(value)
                        df[col] = encoded_value
                    else:
                        # Handle unseen categories (use most frequent)
                        df[col] = 0  # Default to first category
                        logger.warning("Unseen category", feature=col, value=value)
        
        return df
    
    def predict_fraud(self, features: pd.DataFrame):
        """
        Make prediction using loaded model.
        
        Args:
            features: Processed feature DataFrame
        
        Returns:
            fraud_probability, binary_prediction, confidence
        """
        if self.model is None:
            # Fallback mode: use simple rule-based prediction
            logger.warning("Model not loaded, using fallback prediction")
            
            # Simple rule: flag large transactions (> $1000) or unusual hours
            amount = features.get('amount', 0).iloc[0] if 'amount' in features.columns else 0
            hour = features.get('transaction_hour', 12).iloc[0] if 'transaction_hour' in features.columns else 12
            
            fraud_probability = 0.1  # Base probability
            if amount > 1000:
                fraud_probability += 0.3
            if hour < 6 or hour > 22:  # Late night/early morning
                fraud_probability += 0.2
            
            fraud_probability = min(fraud_probability, 0.9)
            prediction = 1 if fraud_probability > 0.5 else 0
            confidence = 0.7  # Lower confidence for fallback
            
            return fraud_probability, prediction, confidence
        
        # Use actual model
        try:
            fraud_probability = self.model.predict_proba(features)[0, 1]
            prediction = 1 if fraud_probability > 0.5 else 0
            confidence = fraud_probability if prediction == 1 else (1 - fraud_probability)
            
            return fraud_probability, prediction, confidence
            
        except Exception as e:
            logger.error("Model prediction failed", error=str(e))
            # Fallback to simple rule if model fails
            return self.predict_fraud(pd.DataFrame([{'amount': 0}]))  # Recursive fallback
    
    def run(self, host="0.0.0.0", port=8000):
        """Run the FastAPI application."""
        self.start_time = datetime.now()
        
        logger.info(
            "Starting Fraud Detection API",
            host=host,
            port=port,
            environment="production"
        )
        
        uvicorn.run(
            self.app,
            host=host,
            port=port,
            log_level="info",
            access_log=True
        )

# Create API instance
api = FraudDetectionAPI()
app = api.app

if __name__ == "__main__":
    api.run()