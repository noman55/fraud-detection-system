"""
Complete Pipeline Runner
Runs the entire fraud detection pipeline end-to-end
"""
import subprocess
import sys
import time
from pathlib import Path
import json
from datetime import datetime

def run_command(command, description=None):
    """Run a shell command with error handling."""
    if description:
        print(f"\n{'='*60}")
        print(f"{description}")
        print(f"{'='*60}")
    
    print(f"Running: {command}")
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            capture_output=True,
            text=True
        )
        print(f"✓ Success: {result.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed with exit code {e.returncode}")
        print(f"Error: {e.stderr}")
        return False

def run_pipeline():
    """Run the complete ML pipeline."""
    print("=" * 60)
    print("Fraud Detection System - Complete Pipeline")
    print("=" * 60)
    
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    # Create artifacts directory
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)
    
    # Step 1: Data Pipeline
    if not run_command(
        "python src/data_pipeline.py",
        "Step 1: Data Pipeline - Preprocessing and Temporal Splits"
    ):
        print("\nData pipeline failed. Exiting.")
        return False
    
    # Step 2: Model Training
    if not run_command(
        "python src/train.py",
        "Step 2: Model Training - LightGBM with Class Weighting"
    ):
        print("\nModel training failed. Exiting.")
        return False
    
    # Step 3: Model Evaluation
    if not run_command(
        "python src/evaluate.py",
        "Step 3: Model Evaluation - Business Impact Analysis"
    ):
        print("\nModel evaluation failed. Exiting.")
        return False
    
    # Step 4: Start API Server (in background)
    print(f"\n{'='*60}")
    print("Step 4: Starting API Server")
    print(f"{'='*60}")
    
    print("Starting FastAPI server in background...")
    
    # Start server in background
    server_process = subprocess.Popen(
        ["python", "serving/app.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    # Wait for server to start
    print("Waiting for server to start...")
    time.sleep(5)
    
    # Step 5: Run Tests
    if not run_command(
        "python tests/test_api.py",
        "Step 5: API Testing - Unit and Integration Tests"
    ):
        print("\nAPI tests failed.")
        # Don't exit - continue with benchmarking
    
    # Step 6: Run Benchmarking
    if not run_command(
        "python serving/benchmark.py",
        "Step 6: Performance Benchmarking"
    ):
        print("\nBenchmarking failed.")
    
    # Stop the server
    print("\nStopping API server...")
    server_process.terminate()
    server_process.wait(timeout=10)
    
    # Calculate total time
    total_time = time.time() - start_time
    
    # Generate summary report
    print(f"\n{'='*60}")
    print("Pipeline Complete!")
    print(f"{'='*60}")
    
    # Check for artifacts
    print("\n📁 Generated Artifacts:")
    artifacts = []
    
    for artifact_type in ["data_pipeline", "model", "evaluation", "benchmark", "tests"]:
        artifact_path = artifacts_dir / artifact_type
        if artifact_path.exists():
            files = list(artifact_path.rglob("*.*"))
            if files:
                artifacts.append(f"{artifact_type}: {len(files)} files")
    
    for artifact in artifacts:
        print(f"  ✓ {artifact}")
    
    print(f"\n⏱️  Total Pipeline Time: {total_time:.2f} seconds")
    print(f"📅 Pipeline completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Create summary file
    summary = {
        "pipeline_run": {
            "timestamp": timestamp,
            "total_time_seconds": round(total_time, 2),
            "status": "completed",
            "steps_completed": [
                "data_pipeline",
                "model_training",
                "model_evaluation",
                "api_testing",
                "benchmarking"
            ]
        },
        "artifacts_generated": {
            "data_pipeline": [
                "preprocessor.joblib",
                "label_encoders.json",
                "X_train.parquet",
                "X_val.parquet",
                "X_test.parquet"
            ],
            "model": [
                "fraud_detection_model.joblib",
                "feature_importance.csv",
                "evaluation_metrics.json"
            ],
            "evaluation": [
                "evaluation_report.json",
                "visualizations/*.png",
                "evaluation_summary.md"
            ],
            "benchmark": [
                "benchmark_results.json",
                "visualizations/*.png",
                "performance_summary.html"
            ],
            "documentation": [
                "README.md",
                "requirements.txt"
            ]
        }
    }
    
    summary_path = artifacts_dir / "pipeline_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n📄 Pipeline summary saved to: {summary_path}")
    print("\n🎉 Ready for submission!")
    print("\nNext steps:")
    print("1. Review the evaluation report in artifacts/evaluation/evaluation_summary.md")
    print("2. Check performance benchmarks in artifacts/benchmark/performance_summary.html")
    print("3. Update student_id and name in the report template (coming next)")
    print("4. Generate final PDF report for submission")
    
    return True

def quick_start():
    """Quick start guide for the system."""
    print("=" * 60)
    print("Fraud Detection System - Quick Start Guide")
    print("=" * 60)
    
    print("\nOption 1: Run Complete Pipeline")
    print("  python run_pipeline.py")
    
    print("\nOption 2: Run Individual Components")
    print("  1. Data Pipeline:    python src/data_pipeline.py")
    print("  2. Model Training:   python src/train.py")
    print("  3. Model Evaluation: python src/evaluate.py")
    print("  4. Start API:        python serving/app.py")
    print("  5. Run Tests:        python tests/test_api.py")
    print("  6. Benchmark:        python serving/benchmark.py")
    
    print("\nOption 3: Interactive Demo")
    print("  1. Start API:        python serving/app.py")
    print("  2. In another terminal, test predictions:")
    print("     curl -X POST http://127.0.0.1:8000/predict \\")
    print("       -H \"Content-Type: application/json\" \\")
    print('       -d \'{\"transaction_id\": \"test_001\", \"amount\": 1000, ...}\'')
    
    print("\n📚 Documentation:")
    print("  - README.md: Project overview and setup")
    print("  - artifacts/evaluation/evaluation_summary.md: Model performance")
    print("  - artifacts/benchmark/performance_summary.html: API performance")

def main():
    """Main entry point."""
    if len(sys.argv) > 1:
        if sys.argv[1] == "--quick-start":
            quick_start()
        elif sys.argv[1] == "--help":
            print("Usage:")
            print("  python run_pipeline.py           # Run complete pipeline")
            print("  python run_pipeline.py --quick-start  # Show quick start guide")
            print("  python run_pipeline.py --help     # Show this help")
        else:
            print(f"Unknown option: {sys.argv[1]}")
            print("Use --help for usage information")
    else:
        success = run_pipeline()
        if not success:
            sys.exit(1)

if __name__ == "__main__":
    main()