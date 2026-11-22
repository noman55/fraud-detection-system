"""
Test Suite for Fraud Detection API
Unit and integration tests for production readiness
"""
import pytest
import requests
import json
import time
from datetime import datetime
import pandas as pd
import numpy as np
from pathlib import Path

# Test data
TEST_TRANSACTION = {
    "transaction_id": "test_txn_001",
    "amount": 150.75,
    "transaction_type": "purchase",
    "merchant_category": "retail",
    "customer_id": "cust_7890",
    "customer_age": 35,
    "account_age_days": 365,
    "country": "US",
    "device_type": "mobile",
    "payment_method": "credit_card",
    "balance_before": 5000.0,
    "balance_after": 4849.25,
    "transaction_hour": 14,
    "transaction_day": 22,
    "transaction_month": 11,
    "transaction_count_1h": 1,
    "transaction_count_24h": 5,
    "avg_transaction_amount_7d": 85.50,
    "transaction_time": datetime.now().isoformat()
}

BASE_URL = "http://127.0.0.1:8000"

class TestAPIHealth:
    """Tests for health and root endpoints."""
    
    def test_root_endpoint(self):
        """Test root endpoint returns expected structure."""
        response = requests.get(f"{BASE_URL}/")
        assert response.status_code == 200
        
        data = response.json()
        assert "service" in data
        assert "version" in data
        assert "status" in data
        assert data["service"] == "Fraud Detection API"
    
    def test_health_endpoint(self):
        """Test health endpoint returns system status."""
        response = requests.get(f"{BASE_URL}/health")
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "preprocessor_loaded" in data
        assert "latency_ms" in data
        assert isinstance(data["latency_ms"], dict)
        assert "p50" in data["latency_ms"]

class TestAPIPredictions:
    """Tests for prediction endpoints."""
    
    def test_single_prediction_valid(self):
        """Test valid single prediction request."""
        response = requests.post(
            f"{BASE_URL}/predict",
            json=TEST_TRANSACTION,
            timeout=10
        )
        assert response.status_code == 200
        
        data = response.json()
        assert "transaction_id" in data
        assert data["transaction_id"] == TEST_TRANSACTION["transaction_id"]
        assert "is_fraud" in data
        assert "fraud_probability" in data
        assert "confidence" in data
        assert "processing_time_ms" in data
        assert data["fraud_probability"] >= 0
        assert data["fraud_probability"] <= 1
        assert data["confidence"] >= 0
        assert data["confidence"] <= 1
    
    def test_prediction_invalid_amount(self):
        """Test prediction with invalid amount."""
        invalid_transaction = TEST_TRANSACTION.copy()
        invalid_transaction["amount"] = -100
        
        response = requests.post(
            f"{BASE_URL}/predict",
            json=invalid_transaction,
            timeout=10
        )
        assert response.status_code == 400  # Validation error
    
    def test_prediction_missing_required_field(self):
        """Test prediction with missing required field."""
        invalid_transaction = TEST_TRANSACTION.copy()
        del invalid_transaction["amount"]  # Remove required field
        
        response = requests.post(
            f"{BASE_URL}/predict",
            json=invalid_transaction,
            timeout=10
        )
        assert response.status_code == 422  # Pydantic validation error
    
    def test_batch_prediction_valid(self):
        """Test valid batch prediction request."""
        batch_request = {
            "transactions": [TEST_TRANSACTION, TEST_TRANSACTION.copy()]
        }
        batch_request["transactions"][1]["transaction_id"] = "test_txn_002"
        
        response = requests.post(
            f"{BASE_URL}/predict/batch",
            json=batch_request,
            timeout=30
        )
        assert response.status_code == 200
        
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 2
        assert data[0]["transaction_id"] == "test_txn_001"
        assert data[1]["transaction_id"] == "test_txn_002"
    
    def test_batch_prediction_too_large(self):
        """Test batch prediction with too many transactions."""
        transactions = [TEST_TRANSACTION.copy() for _ in range(1001)]
        for i, tx in enumerate(transactions):
            tx["transaction_id"] = f"batch_txn_{i:04d}"
        
        batch_request = {"transactions": transactions}
        
        response = requests.post(
            f"{BASE_URL}/predict/batch",
            json=batch_request,
            timeout=30
        )
        assert response.status_code == 400  # Batch size limit exceeded

class TestAPIErrorHandling:
    """Tests for error handling and edge cases."""
    
    def test_invalid_json(self):
        """Test request with invalid JSON."""
        response = requests.post(
            f"{BASE_URL}/predict",
            data="invalid json",
            headers={"Content-Type": "application/json"},
            timeout=10
        )
        assert response.status_code == 422
    
    def test_nonexistent_endpoint(self):
        """Test request to nonexistent endpoint."""
        response = requests.get(f"{BASE_URL}/nonexistent", timeout=5)
        assert response.status_code == 404
    
    def test_rate_limiting(self):
        """Test performance under rapid requests."""
        start_time = time.time()
        responses = []
        
        # Make 20 rapid requests
        for i in range(20):
            transaction = TEST_TRANSACTION.copy()
            transaction["transaction_id"] = f"rate_test_{i:04d}"
            
            response = requests.post(
                f"{BASE_URL}/predict",
                json=transaction,
                timeout=10
            )
            responses.append(response.status_code)
        
        end_time = time.time()
        
        # Should all succeed (no rate limiting implemented, but test that they work)
        success_rate = sum(1 for code in responses if code == 200) / len(responses)
        assert success_rate >= 0.9, f"Success rate too low: {success_rate:.2%}"
        
        # Should complete within reasonable time
        total_time = end_time - start_time
        assert total_time < 10, f"Took too long: {total_time:.2f}s"

class TestAPISchemaValidation:
    """Tests for Pydantic schema validation."""
    
    def test_country_code_validation(self):
        """Test country code validation."""
        transaction = TEST_TRANSACTION.copy()
        transaction["country"] = "USA"  # Invalid - should be 2-letter code
        
        response = requests.post(
            f"{BASE_URL}/predict",
            json=transaction,
            timeout=10
        )
        assert response.status_code == 422  # Validation error
    
    def test_enum_validation(self):
        """Test enum field validation."""
        transaction = TEST_TRANSACTION.copy()
        transaction["transaction_type"] = "invalid_type"  # Not in enum
        
        response = requests.post(
            f"{BASE_URL}/predict",
            json=transaction,
            timeout=10
        )
        assert response.status_code == 422  # Validation error
    
    def test_numeric_bounds(self):
        """Test numeric field bounds validation."""
        transaction = TEST_TRANSACTION.copy()
        transaction["amount"] = -10  # Negative amount
        
        response = requests.post(
            f"{BASE_URL}/predict",
            json=transaction,
            timeout=10
        )
        assert response.status_code == 422  # Validation error

class TestAPIPerformance:
    """Performance tests."""
    
    def test_prediction_latency(self):
        """Test that prediction latency is reasonable."""
        latencies = []
        
        for i in range(10):
            transaction = TEST_TRANSACTION.copy()
            transaction["transaction_id"] = f"latency_test_{i:04d}"
            
            start_time = time.perf_counter()
            response = requests.post(
                f"{BASE_URL}/predict",
                json=transaction,
                timeout=10
            )
            end_time = time.perf_counter()
            
            assert response.status_code == 200
            latencies.append((end_time - start_time) * 1000)  # Convert to ms
        
        mean_latency = np.mean(latencies)
        p95_latency = np.percentile(latencies, 95)
        
        print(f"\nPrediction Latency Stats:")
        print(f"  Mean: {mean_latency:.2f} ms")
        print(f"  p95: {p95_latency:.2f} ms")
        
        # Assert reasonable latency for fraud detection
        assert p95_latency < 500, f"p95 latency too high: {p95_latency:.2f}ms"
    
    def test_concurrent_performance(self):
        """Test performance under concurrent load."""
        import concurrent.futures
        
        def make_request(i):
            transaction = TEST_TRANSACTION.copy()
            transaction["transaction_id"] = f"concurrent_{i:06d}"
            
            try:
                response = requests.post(
                    f"{BASE_URL}/predict",
                    json=transaction,
                    timeout=10
                )
                return response.status_code, (time.perf_counter() - start_time) * 1000
            except Exception as e:
                return None, str(e)
        
        n_requests = 20
        start_time = time.perf_counter()
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(make_request, i) for i in range(n_requests)]
            
            results = []
            latencies = []
            
            for future in concurrent.futures.as_completed(futures):
                status_code, latency = future.result()
                if status_code:
                    results.append(status_code)
                    latencies.append(latency)
        
        end_time = time.perf_counter()
        total_time = end_time - start_time
        
        success_rate = sum(1 for code in results if code == 200) / len(results)
        
        print(f"\nConcurrent Test Results:")
        print(f"  Total requests: {n_requests}")
        print(f"  Successful: {sum(1 for code in results if code == 200)}")
        print(f"  Success rate: {success_rate:.2%}")
        print(f"  Total time: {total_time:.2f}s")
        print(f"  Throughput: {n_requests / total_time:.2f} req/s")
        print(f"  Mean latency: {np.mean(latencies):.2f} ms")
        print(f"  p95 latency: {np.percentile(latencies, 95):.2f} ms")
        
        assert success_rate >= 0.8, f"Success rate too low: {success_rate:.2%}"

def run_tests():
    """Run all tests and generate a report."""
    print("=" * 60)
    print("Running Fraud Detection API Tests")
    print("=" * 60)
    
    test_results = {
        "timestamp": datetime.now().isoformat(),
        "tests_run": 0,
        "tests_passed": 0,
        "tests_failed": 0,
        "test_details": []
    }
    
    # List all test classes and methods
    test_classes = [
        TestAPIHealth,
        TestAPIPredictions,
        TestAPIErrorHandling,
        TestAPISchemaValidation,
        TestAPIPerformance
    ]
    
    for test_class in test_classes:
        test_instance = test_class()
        
        # Get all test methods (starting with 'test_')
        test_methods = [method for method in dir(test_class) 
                       if method.startswith('test_') and callable(getattr(test_class, method))]
        
        for method_name in test_methods:
            test_method = getattr(test_instance, method_name)
            
            test_info = {
                "class": test_class.__name__,
                "method": method_name,
                "status": "pending",
                "error": None,
                "duration_ms": 0
            }
            
            try:
                start_time = time.perf_counter()
                test_method()
                end_time = time.perf_counter()
                
                test_info["status"] = "passed"
                test_info["duration_ms"] = (end_time - start_time) * 1000
                test_results["tests_passed"] += 1
                print(f"✓ {test_class.__name__}.{method_name}")
                
            except Exception as e:
                test_info["status"] = "failed"
                test_info["error"] = str(e)
                test_results["tests_failed"] += 1
                print(f"✗ {test_class.__name__}.{method_name}: {e}")
            
            test_results["tests_run"] += 1
            test_results["test_details"].append(test_info)
    
    # Generate summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    print(f"Tests Run: {test_results['tests_run']}")
    print(f"Tests Passed: {test_results['tests_passed']}")
    print(f"Tests Failed: {test_results['tests_failed']}")
    print(f"Pass Rate: {test_results['tests_passed'] / test_results['tests_run'] * 100:.1f}%")
    
    # Save results
    artifacts_dir = Path("artifacts/tests")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    
    with open(artifacts_dir / "test_results.json", "w") as f:
        json.dump(test_results, f, indent=2)
    
    print(f"\nTest results saved to {artifacts_dir / 'test_results.json'}")
    
    return test_results

if __name__ == "__main__":
    # First check if API is running
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        if response.status_code != 200:
            print("⚠️  API is not running correctly. Please start it first.")
            print("Run: python serving/app.py")
            exit(1)
    except requests.RequestException:
        print("⚠️  API is not accessible. Please start it first.")
        print("Run: python serving/app.py")
        exit(1)
    
    # Run tests
    results = run_tests()
    
    if results["tests_failed"] > 0:
        exit(1)
    else:
        exit(0)