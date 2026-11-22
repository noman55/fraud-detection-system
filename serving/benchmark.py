"""
Performance Benchmarking and Profiling Script
Measures latency percentiles, throughput, and system limits
"""
import requests
import pandas as pd
import numpy as np
import time
import concurrent.futures
import json
from datetime import datetime, timedelta
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Tuple
import statistics
import warnings
warnings.filterwarnings('ignore')

class APIBenchmark:
    """Benchmarking utility for Fraud Detection API."""
    
    def __init__(self, base_url="http://127.0.0.1:8000"):
        self.base_url = base_url.rstrip('/')
        self.results = []
        
    def generate_test_transactions(self, n: int = 100) -> List[Dict]:
        """
        Generate realistic test transactions for benchmarking.
        
        Args:
            n: Number of transactions to generate
        
        Returns:
            List of transaction dictionaries
        """
        transactions = []
        
        for i in range(n):
            # Generate realistic transaction data
            amount = np.random.exponential(scale=100)  # Most transactions small
            if np.random.random() < 0.01:  # 1% very large transactions
                amount = np.random.uniform(1000, 10000)
            
            transaction = {
                "transaction_id": f"benchmark_txn_{i:06d}",
                "amount": round(amount, 2),
                "transaction_type": np.random.choice(
                    ["purchase", "transfer", "withdrawal", "payment"],
                    p=[0.6, 0.2, 0.15, 0.05]
                ),
                "merchant_category": np.random.choice(
                    ["retail", "travel", "entertainment", "utilities", "other"],
                    p=[0.4, 0.2, 0.15, 0.15, 0.1]
                ),
                "customer_id": f"cust_{np.random.randint(1000, 9999):04d}",
                "customer_age": int(np.random.normal(35, 10)),
                "account_age_days": int(np.random.exponential(scale=365)),
                "country": np.random.choice(["US", "UK", "CA", "AU", "DE"], p=[0.5, 0.2, 0.1, 0.1, 0.1]),
                "device_type": np.random.choice(["mobile", "desktop", "tablet"], p=[0.6, 0.3, 0.1]),
                "payment_method": np.random.choice(
                    ["credit_card", "debit_card", "bank_transfer"],
                    p=[0.5, 0.3, 0.2]
                ),
                "balance_before": round(np.random.normal(5000, 2000), 2),
                "balance_after": 0,  # Will be calculated
                "transaction_hour": np.random.randint(0, 24),
                "transaction_day": np.random.randint(1, 29),
                "transaction_month": np.random.randint(1, 13),
                "transaction_count_1h": np.random.poisson(0.5),
                "transaction_count_24h": np.random.poisson(5),
                "avg_transaction_amount_7d": round(np.random.exponential(scale=80), 2),
                "transaction_time": datetime.now().isoformat()
            }
            
            # Calculate balance_after
            transaction["balance_after"] = round(
                transaction["balance_before"] - transaction["amount"], 2
            )
            
            transactions.append(transaction)
        
        return transactions
    
    def test_health_endpoint(self, n_requests: int = 100) -> Dict[str, Any]:
        """
        Test the health endpoint for baseline performance.
        
        Args:
            n_requests: Number of requests to send
        
        Returns:
            Performance metrics
        """
        print(f"\nTesting health endpoint ({n_requests} requests)...")
        
        latencies = []
        errors = 0
        
        for i in range(n_requests):
            start_time = time.perf_counter()
            
            try:
                response = requests.get(f"{self.base_url}/health", timeout=5)
                response.raise_for_status()
            except requests.RequestException as e:
                errors += 1
                latencies.append(float('inf'))  # Mark as failed
                continue
            
            end_time = time.perf_counter()
            latencies.append((end_time - start_time) * 1000)  # Convert to ms
            
            if i % 20 == 0:
                print(f"  Request {i+1}/{n_requests} completed")
        
        # Calculate metrics
        successful_latencies = [l for l in latencies if l != float('inf')]
        
        metrics = {
            "endpoint": "/health",
            "total_requests": n_requests,
            "successful_requests": len(successful_latencies),
            "error_rate": errors / n_requests if n_requests > 0 else 0,
            "latency_ms": {
                "mean": statistics.mean(successful_latencies) if successful_latencies else 0,
                "p50": np.percentile(successful_latencies, 50) if successful_latencies else 0,
                "p95": np.percentile(successful_latencies, 95) if successful_latencies else 0,
                "p99": np.percentile(successful_latencies, 99) if successful_latencies else 0,
                "min": min(successful_latencies) if successful_latencies else 0,
                "max": max(successful_latencies) if successful_latencies else 0,
            },
            "throughput_rps": n_requests / (sum(successful_latencies) / 1000) if successful_latencies else 0
        }
        
        print(f"  Completed: {metrics['successful_requests']}/{n_requests} successful")
        print(f"  Error rate: {metrics['error_rate']:.2%}")
        print(f"  Mean latency: {metrics['latency_ms']['mean']:.2f} ms")
        print(f"  p95 latency: {metrics['latency_ms']['p95']:.2f} ms")
        
        self.results.append(metrics)
        return metrics
    
    def test_single_prediction(self, n_requests: int = 100) -> Dict[str, Any]:
        """
        Test single transaction predictions.
        
        Args:
            n_requests: Number of prediction requests to send
        
        Returns:
            Performance metrics
        """
        print(f"\nTesting single predictions ({n_requests} requests)...")
        
        transactions = self.generate_test_transactions(n_requests)
        latencies = []
        errors = 0
        predictions = []
        
        for i, transaction in enumerate(transactions):
            start_time = time.perf_counter()
            
            try:
                response = requests.post(
                    f"{self.base_url}/predict",
                    json=transaction,
                    timeout=10  # Longer timeout for predictions
                )
                response.raise_for_status()
                
                result = response.json()
                predictions.append(result["is_fraud"])
                
            except requests.RequestException as e:
                errors += 1
                latencies.append(float('inf'))
                continue
            
            end_time = time.perf_counter()
            latencies.append((end_time - start_time) * 1000)
            
            if i % 20 == 0:
                print(f"  Request {i+1}/{n_requests} completed")
        
        # Calculate metrics
        successful_latencies = [l for l in latencies if l != float('inf')]
        
        metrics = {
            "endpoint": "/predict",
            "total_requests": n_requests,
            "successful_requests": len(successful_latencies),
            "error_rate": errors / n_requests if n_requests > 0 else 0,
            "latency_ms": {
                "mean": statistics.mean(successful_latencies) if successful_latencies else 0,
                "p50": np.percentile(successful_latencies, 50) if successful_latencies else 0,
                "p95": np.percentile(successful_latencies, 95) if successful_latencies else 0,
                "p99": np.percentile(successful_latencies, 99) if successful_latencies else 0,
                "min": min(successful_latencies) if successful_latencies else 0,
                "max": max(successful_latencies) if successful_latencies else 0,
            },
            "throughput_rps": n_requests / (sum(successful_latencies) / 1000) if successful_latencies else 0,
            "fraud_rate": sum(predictions) / len(predictions) if predictions else 0,
            "predictions_made": len(predictions)
        }
        
        print(f"  Completed: {metrics['successful_requests']}/{n_requests} successful")
        print(f"  Error rate: {metrics['error_rate']:.2%}")
        print(f"  Mean latency: {metrics['latency_ms']['mean']:.2f} ms")
        print(f"  p95 latency: {metrics['latency_ms']['p95']:.2f} ms")
        print(f"  Fraud predictions: {sum(predictions)}/{len(predictions)} ({metrics['fraud_rate']:.2%})")
        
        self.results.append(metrics)
        return metrics
    
    def test_batch_prediction(self, batch_sizes: List[int] = [10, 50, 100]) -> Dict[str, Any]:
        """
        Test batch predictions with different batch sizes.
        
        Args:
            batch_sizes: List of batch sizes to test
        
        Returns:
            Performance metrics for each batch size
        """
        print(f"\nTesting batch predictions...")
        
        all_metrics = {}
        
        for batch_size in batch_sizes:
            print(f"\n  Batch size: {batch_size}")
            
            transactions = self.generate_test_transactions(batch_size)
            
            start_time = time.perf_counter()
            try:
                response = requests.post(
                    f"{self.base_url}/predict/batch",
                    json={"transactions": transactions},
                    timeout=30  # Longer timeout for batches
                )
                response.raise_for_status()
                
                results = response.json()
                
            except requests.RequestException as e:
                print(f"    Error: {e}")
                all_metrics[batch_size] = {
                    "success": False,
                    "error": str(e)
                }
                continue
            
            end_time = time.perf_counter()
            processing_time_ms = (end_time - start_time) * 1000
            
            metrics = {
                "batch_size": batch_size,
                "processing_time_ms": processing_time_ms,
                "avg_latency_per_txn_ms": processing_time_ms / batch_size,
                "throughput_tps": batch_size / (processing_time_ms / 1000),
                "successful": True,
                "predictions_made": len(results),
                "fraud_predictions": sum(r["is_fraud"] for r in results)
            }
            
            print(f"    Processing time: {processing_time_ms:.2f} ms")
            print(f"    Avg per transaction: {metrics['avg_latency_per_txn_ms']:.2f} ms")
            print(f"    Throughput: {metrics['throughput_tps']:.2f} tps")
            print(f"    Fraud predictions: {metrics['fraud_predictions']}/{batch_size}")
            
            all_metrics[batch_size] = metrics
        
        self.results.append({"batch_tests": all_metrics})
        return all_metrics
    
    def test_concurrent_load(self, n_concurrent: int = 10, requests_per_thread: int = 20) -> Dict[str, Any]:
        """
        Test API under concurrent load.
        
        Args:
            n_concurrent: Number of concurrent threads
            requests_per_thread: Requests per thread
        
        Returns:
            Load test metrics
        """
        print(f"\nTesting concurrent load ({n_concurrent} threads, {requests_per_thread} requests/thread)...")
        
        total_requests = n_concurrent * requests_per_thread
        transactions = self.generate_test_transactions(total_requests)
        
        def make_request(thread_id: int, request_indices: List[int]):
            """Worker function for concurrent requests."""
            thread_latencies = []
            thread_errors = 0
            
            for i in request_indices:
                transaction = transactions[i]
                
                start_time = time.perf_counter()
                try:
                    response = requests.post(
                        f"{self.base_url}/predict",
                        json=transaction,
                        timeout=10
                    )
                    response.raise_for_status()
                except requests.RequestException:
                    thread_errors += 1
                    thread_latencies.append(float('inf'))
                    continue
                
                end_time = time.perf_counter()
                thread_latencies.append((end_time - start_time) * 1000)
            
            return thread_latencies, thread_errors
        
        # Distribute requests among threads
        indices_per_thread = np.array_split(range(total_requests), n_concurrent)
        
        start_time = time.perf_counter()
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_concurrent) as executor:
            futures = []
            for thread_id, indices in enumerate(indices_per_thread):
                future = executor.submit(make_request, thread_id, list(indices))
                futures.append(future)
            
            # Collect results
            all_latencies = []
            total_errors = 0
            
            for future in concurrent.futures.as_completed(futures):
                thread_latencies, thread_errors = future.result()
                all_latencies.extend(thread_latencies)
                total_errors += thread_errors
        
        end_time = time.perf_counter()
        total_time_ms = (end_time - start_time) * 1000
        
        # Calculate metrics
        successful_latencies = [l for l in all_latencies if l != float('inf')]
        
        metrics = {
            "test_type": "concurrent_load",
            "concurrent_threads": n_concurrent,
            "total_requests": total_requests,
            "successful_requests": len(successful_latencies),
            "error_rate": total_errors / total_requests if total_requests > 0 else 0,
            "total_time_ms": total_time_ms,
            "throughput_rps": total_requests / (total_time_ms / 1000),
            "latency_ms": {
                "mean": statistics.mean(successful_latencies) if successful_latencies else 0,
                "p50": np.percentile(successful_latencies, 50) if successful_latencies else 0,
                "p95": np.percentile(successful_latencies, 95) if successful_latencies else 0,
                "p99": np.percentile(successful_latencies, 99) if successful_latencies else 0,
                "min": min(successful_latencies) if successful_latencies else 0,
                "max": max(successful_latencies) if successful_latencies else 0,
            }
        }
        
        print(f"  Completed: {metrics['successful_requests']}/{total_requests} successful")
        print(f"  Error rate: {metrics['error_rate']:.2%}")
        print(f"  Total time: {total_time_ms:.2f} ms")
        print(f"  Throughput: {metrics['throughput_rps']:.2f} requests/second")
        print(f"  Mean latency: {metrics['latency_ms']['mean']:.2f} ms")
        print(f"  p95 latency: {metrics['latency_ms']['p95']:.2f} ms")
        
        self.results.append(metrics)
        return metrics
    
    def create_visualizations(self, save_path="artifacts/benchmark"):
        """Create visualizations from benchmark results."""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        if not self.results:
            print("No results to visualize")
            return
        
        # Combine results
        df_data = []
        for result in self.results:
            if isinstance(result, dict) and 'endpoint' in result:
                df_data.append({
                    'endpoint': result['endpoint'],
                    'error_rate': result['error_rate'],
                    'mean_latency_ms': result['latency_ms']['mean'],
                    'p95_latency_ms': result['latency_ms']['p95'],
                    'p99_latency_ms': result['latency_ms']['p99'],
                    'throughput_rps': result.get('throughput_rps', 0)
                })
        
        if not df_data:
            return
        
        df = pd.DataFrame(df_data)
        
        # 1. Latency comparison bar chart
        plt.figure(figsize=(12, 8))
        
        x = range(len(df))
        width = 0.25
        
        plt.bar([i - width for i in x], df['mean_latency_ms'], width, label='Mean', alpha=0.8)
        plt.bar(x, df['p95_latency_ms'], width, label='p95', alpha=0.8)
        plt.bar([i + width for i in x], df['p99_latency_ms'], width, label='p99', alpha=0.8)
        
        plt.xlabel('Endpoint', fontsize=12)
        plt.ylabel('Latency (ms)', fontsize=12)
        plt.title('API Endpoint Latency Comparison', fontsize=14)
        plt.xticks(x, df['endpoint'])
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path / 'latency_comparison.png', dpi=150)
        
        # 2. Throughput vs Error Rate scatter plot
        plt.figure(figsize=(10, 6))
        plt.scatter(df['throughput_rps'], df['error_rate'], s=100, alpha=0.6)
        
        for i, row in df.iterrows():
            plt.annotate(row['endpoint'], 
                        (row['throughput_rps'], row['error_rate']),
                        xytext=(5, 5), textcoords='offset points')
        
        plt.xlabel('Throughput (requests/second)', fontsize=12)
        plt.ylabel('Error Rate', fontsize=12)
        plt.title('Throughput vs Error Rate', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path / 'throughput_vs_error.png', dpi=150)
        
        # 3. Performance summary table
        summary_html = df.to_html(index=False, float_format=lambda x: f'{x:.2f}')
        
        with open(save_path / 'performance_summary.html', 'w') as f:
            f.write(f"""
            <html>
                <head>
                    <title>Performance Benchmark Summary</title>
                    <style>
                        body {{ font-family: Arial, sans-serif; margin: 20px; }}
                        table {{ border-collapse: collapse; width: 100%; }}
                        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                        th {{ background-color: #4CAF50; color: white; }}
                        tr:nth-child(even) {{ background-color: #f2f2f2; }}
                        .good {{ color: green; font-weight: bold; }}
                        .warning {{ color: orange; font-weight: bold; }}
                        .bad {{ color: red; font-weight: bold; }}
                    </style>
                </head>
                <body>
                    <h1>Fraud Detection API Performance Benchmark</h1>
                    <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                    {summary_html}
                    
                    <h2>Performance Assessment</h2>
                    <ul>
                        <li><span class="{'good' if df['mean_latency_ms'].max() < 100 else 'warning' if df['mean_latency_ms'].max() < 200 else 'bad'}">
                            Mean Latency: {'Excellent' if df['mean_latency_ms'].max() < 100 else 'Good' if df['mean_latency_ms'].max() < 200 else 'Needs Improvement'}
                        </span></li>
                        <li><span class="{'good' if df['p95_latency_ms'].max() < 200 else 'warning' if df['p95_latency_ms'].max() < 500 else 'bad'}">
                            p95 Latency: {'Excellent' if df['p95_latency_ms'].max() < 200 else 'Good' if df['p95_latency_ms'].max() < 500 else 'Needs Improvement'}
                        </span></li>
                        <li><span class="{'good' if df['error_rate'].max() < 0.01 else 'warning' if df['error_rate'].max() < 0.05 else 'bad'}">
                            Error Rate: {'Excellent' if df['error_rate'].max() < 0.01 else 'Good' if df['error_rate'].max() < 0.05 else 'Needs Improvement'}
                        </span></li>
                    </ul>
                </body>
            </html>
            """)
        
        # Save raw results
        with open(save_path / 'benchmark_results.json', 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        print(f"\nVisualizations saved to {save_path}")
        
        # Close all plots
        plt.close('all')
    
    def run_comprehensive_benchmark(self):
        """Run a comprehensive benchmark suite."""
        print("=" * 60)
        print("Fraud Detection API Performance Benchmark")
        print("=" * 60)
        
        # Check if API is running
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            if response.status_code == 200:
                print("✓ API is running and accessible")
            else:
                print(f"✗ API returned status {response.status_code}")
                return
        except requests.RequestException as e:
            print(f"✗ API is not accessible: {e}")
            print("Please start the API first with: python serving/app.py")
            return
        
        # Run benchmarks
        print("\nStarting benchmarks...")
        
        # 1. Health endpoint baseline
        health_metrics = self.test_health_endpoint(n_requests=100)
        
        # 2. Single predictions
        single_metrics = self.test_single_prediction(n_requests=200)
        
        # 3. Batch predictions
        batch_metrics = self.test_batch_prediction(batch_sizes=[10, 50, 100])
        
        # 4. Concurrent load test
        load_metrics = self.test_concurrent_load(n_concurrent=10, requests_per_thread=20)
        
        # 5. Create visualizations
        self.create_visualizations()
        
        print("\n" + "=" * 60)
        print("Benchmark Complete!")
        print("=" * 60)
        
        # Final summary
        print("\n🎯 Performance Summary:")
        print(f"  Health Endpoint Latency: {health_metrics['latency_ms']['p95']:.2f} ms (p95)")
        print(f"  Single Prediction Latency: {single_metrics['latency_ms']['p95']:.2f} ms (p95)")
        print(f"  Concurrent Throughput: {load_metrics['throughput_rps']:.2f} requests/second")
        print(f"  Overall Error Rate: {max(h['error_rate'] for h in [health_metrics, single_metrics]):.2%}")
        
        # Check against SLA targets
        print("\n📊 SLA Compliance Check:")
        
        sla_checks = [
            ("Single prediction p95 < 200ms", single_metrics['latency_ms']['p95'] < 200),
            ("Error rate < 1%", max(h['error_rate'] for h in [health_metrics, single_metrics]) < 0.01),
            ("Throughput > 50 RPS", load_metrics['throughput_rps'] > 50),
        ]
        
        for check, passed in sla_checks:
            status = "✓ PASS" if passed else "✗ FAIL"
            print(f"  {status} - {check}")
        
        return self.results

def main():
    """Run the benchmark."""
    benchmark = APIBenchmark()
    results = benchmark.run_comprehensive_benchmark()
    
    return results

if __name__ == "__main__":
    results = main()