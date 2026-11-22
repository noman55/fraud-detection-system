"""
Generate Final PDF Report for Submission
"""
import subprocess
import json
from pathlib import Path
from datetime import datetime
import sys

def check_dependencies():
    """Check if required tools are installed."""
    required = ['pandoc']
    missing = []
    
    for tool in required:
        try:
            subprocess.run([tool, '--version'], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            missing.append(tool)
    
    return missing

def get_user_info():
    """Get student information interactively."""
    print("\n" + "="*60)
    print("Final Report Generation")
    print("="*60)
    
    print("\n🚀 Let me help you create your submission PDF!")
    
    student_id = input("\n📝 Enter your Student ID (e.g., 2023HT01001): ").strip()
    student_name = input("👤 Enter your Full Name (e.g., Aman Verma): ").strip()
    github_repo = input("🔗 Enter your GitHub Repository URL: ").strip()
    
    return {
        'student_id': student_id,
        'student_name': student_name,
        'github_repo': github_repo,
        'submission_date': datetime.now().strftime('%Y-%m-%d')
    }

def generate_final_report(student_info):
    """Generate the final PDF report."""
    # Read template
    with open('REPORT_TEMPLATE.md', 'r') as f:
        template = f.read()
    
    # Replace placeholders
    report = template
    replacements = {
        '[YOUR_STUDENT_ID]': student_info['student_id'],
        '[YOUR_FULL_NAME]': student_info['student_name'],
        '[YOUR_GITHUB_REPO_URL]': student_info['github_repo'],
        '[SUBMISSION_DATE]': student_info['submission_date']
    }
    
    for placeholder, value in replacements.items():
        report = report.replace(placeholder, value)
    
    # Save customized report
    customized_report_path = f"CUSTOMIZED_REPORT_{student_info['student_id']}.md"
    with open(customized_report_path, 'w') as f:
        f.write(report)
    
    print(f"\n✅ Customized report saved to: {customized_report_path}")
    
    return customized_report_path

def convert_to_pdf(markdown_file, student_info):
    """Convert markdown to PDF using pandoc."""
    pdf_filename = f"MLME_Assignment_{student_info['student_id']}_{student_info['student_name'].replace(' ', '_')}.pdf"
    
    print(f"\n📄 Converting to PDF: {pdf_filename}")
    
    try:
        # Try using pandoc
        result = subprocess.run([
            'pandoc', markdown_file,
            '-o', pdf_filename,
            '--pdf-engine=xelatex',
            '-V', 'geometry:margin=1in',
            '-V', 'fontsize=12pt',
            '-V', 'documentclass=article'
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"✅ PDF generated successfully: {pdf_filename}")
            return pdf_filename
        else:
            print(f"⚠️ Pandoc failed: {result.stderr}")
            return None
            
    except Exception as e:
        print(f"⚠️ Could not generate PDF: {e}")
        print("\n📋 Alternative options:")
        print("1. Use VS Code Markdown PDF extension")
        print("2. Use online converter: https://md2pdf.netlify.app/")
        print("3. Copy content to Google Docs and export as PDF")
        return None

def check_artifacts():
    """Check if pipeline artifacts exist."""
    artifacts_dir = Path('artifacts')
    if not artifacts_dir.exists():
        print("\n⚠️ No artifacts found. Run the pipeline first:")
        print("  python run_pipeline.py")
        return False
    
    # Check key artifacts
    required_artifacts = [
        artifacts_dir / 'evaluation' / 'evaluation_summary.md',
        artifacts_dir / 'benchmark' / 'benchmark_results.json',
        artifacts_dir / 'model' / 'evaluation_metrics.json'
    ]
    
    missing = []
    for artifact in required_artifacts:
        if not artifact.exists():
            missing.append(str(artifact))
    
    if missing:
        print("\n⚠️ Some artifacts missing:")
        for m in missing:
            print(f"  - {m}")
        print("\nPlease run the complete pipeline first.")
        return False
    
    return True

def create_submission_package(student_info, pdf_file=None):
    """Create final submission package."""
    print("\n" + "="*60)
    print("Submission Package Ready!")
    print("="*60)
    
    submission_dir = f"SUBMISSION_{student_info['student_id']}"
    Path(submission_dir).mkdir(exist_ok=True)
    
    files_to_copy = []
    
    # PDF report
    if pdf_file and Path(pdf_file).exists():
        files_to_copy.append(pdf_file)
    
    # Customized report
    customized_report = f"CUSTOMIZED_REPORT_{student_info['student_id']}.md"
    if Path(customized_report).exists():
        files_to_copy.append(customized_report)
    
    # Key artifacts summary
    artifacts_summary = {
        'submission_info': student_info,
        'artifacts_generated': [],
        'timestamp': datetime.now().isoformat()
    }
    
    # List artifacts
    artifacts_dir = Path('artifacts')
    if artifacts_dir.exists():
        for artifact_type in ['data_pipeline', 'model', 'evaluation', 'benchmark', 'tests']:
            artifact_path = artifacts_dir / artifact_type
            if artifact_path.exists():
                files = list(artifact_path.rglob("*.*"))
                if files:
                    artifacts_summary['artifacts_generated'].append({
                        'type': artifact_type,
                        'file_count': len(files),
                        'files': [str(f.relative_to(artifacts_dir)) for f in files[:5]]
                    })
    
    # Save summary
    summary_file = submission_dir + "/submission_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(artifacts_summary, f, indent=2)
    
    # Copy files
    for file in files_to_copy:
        if Path(file).exists():
            subprocess.run(['cp', file, submission_dir])
    
    print(f"\n📦 Submission package created in: {submission_dir}/")
    print(f"📋 Summary: {submission_dir}/submission_summary.json")
    
    return submission_dir

def main():
    """Main function to generate final submission."""
    print("=" * 60)
    print("BITS Pilani ML Assignment - Final Report Generator")
    print("=" * 60)
    
    # Step 1: Check dependencies
    print("\n🔍 Checking dependencies...")
    missing = check_dependencies()
    if missing:
        print(f"⚠️ Missing tools: {', '.join(missing)}")
        print("\nInstall missing tools:")
        print("  macOS: brew install pandoc")
        print("  Ubuntu: sudo apt-get install pandoc")
        print("  Windows: Download from https://pandoc.org/installing.html")
        print("\nYou can still generate the markdown file without PDF conversion.")
    
    # Step 2: Check if pipeline was run
    print("\n🔍 Checking pipeline artifacts...")
    if not check_artifacts():
        print("\nWould you like to run the pipeline now?")
        response = input("(y/n): ").lower().strip()
        if response == 'y':
            print("\n🚀 Running complete pipeline...")
            subprocess.run(['python', 'run_pipeline.py'])
        else:
            print("\n⚠️ Please run the pipeline first:")
            print("  python run_pipeline.py")
            return
    
    # Step 3: Get student information
    student_info = get_user_info()
    
    # Step 4: Generate customized report
    print("\n📝 Generating customized report...")
    customized_report = generate_final_report(student_info)
    
    # Step 5: Convert to PDF
    pdf_file = None
    if not missing:  # Only try if pandoc is available
        pdf_file = convert_to_pdf(customized_report, student_info)
    else:
        print("\n📋 Since pandoc is not available, you'll need to:")
        print("1. Open the customized markdown file in VS Code")
        print("2. Install 'Markdown PDF' extension")
        print("3. Right-click and select 'Markdown PDF: Export (pdf)'")
    
    # Step 6: Create submission package
    submission_dir = create_submission_package(student_info, pdf_file)
    
    # Step 7: Final instructions
    print("\n" + "="*60)
    print("🎉 READY TO SUBMIT!")
    print("="*60)
    
    print(f"\n📤 Submit the following to BITS LMS:")
    print(f"1. PDF File: {pdf_file if pdf_file else 'MLME_Assignment_[your_details].pdf'}")
    print(f"2. GitHub Repository: {student_info['github_repo']}")
    
    print("\n📋 Submission Checklist:")
    print("✅ PDF includes Student ID and Name in filename")
    print("✅ PDF contains GitHub repository link")
    print("✅ GitHub repository is PUBLIC")
    print("✅ Repository contains all source code")
    print("✅ Repository has README with setup instructions")
    
    print("\n🚀 Quick verification commands:")
    print(f"curl {student_info['github_repo']}  # Check repo is accessible")
    print(f"ls -la {submission_dir}/  # Check submission files")
    
    return submission_dir

if __name__ == "__main__":
    main()