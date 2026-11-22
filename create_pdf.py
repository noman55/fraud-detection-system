"""
Simple PDF Creation Script
Creates a proper PDF from the report text
"""
import subprocess
import sys
from pathlib import Path

def create_simple_pdf():
    """Create a simple PDF using basic tools."""
    print("Creating submission PDF...")
    
    # Convert text to PDF using basic approach
    txt_file = "MLME_Assignment_2025EM1200253_MOHAMMED_NOMAN_RAZVI.txt"
    pdf_file = "MLME_Assignment_2025EM1200253_MOHAMMED_NOMAN_RAZVI.pdf"
    
    # Method 1: Try using enscript (common on UNIX)
    try:
        print("Trying enscript method...")
        result = subprocess.run([
            "enscript", txt_file,
            "-o", "-",
            "--font=Courier10",
            "--header='Production Fraud Detection System | MOHAMMED NOMAN RAZVI (2025EM1200253)'"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            # Convert PS to PDF using ps2pdf
            subprocess.run(["ps2pdf", "-", pdf_file], input=result.stdout)
            print(f"✅ PDF created: {pdf_file}")
            return True
    except Exception as e:
        print(f"Enscript method failed: {e}")
    
    # Method 2: Try using pandoc if available
    try:
        print("Trying pandoc method...")
        subprocess.run([
            "pandoc", txt_file,
            "-o", pdf_file,
            "--pdf-engine=xelatex",
            "-V", "geometry:margin=1in",
            "-V", "fontsize=11pt",
            "-V", "documentclass=article"
        ], check=True)
        print(f"✅ PDF created: {pdf_file}")
        return True
    except Exception as e:
        print(f"Pandoc method failed: {e}")
    
    # Method 3: Create HTML and suggest printing
    print("\n⚠️  Could not create PDF automatically. Here are your options:")
    print("\nOption 1: Use VS Code (Recommended):")
    print("   1. Open 'CUSTOMIZED_REPORT_2025EM1200253.md' in VS Code")
    print("   2. Install 'Markdown PDF' extension")
    print("   3. Right-click → 'Markdown PDF: Export (pdf)'")
    print("   4. Save as 'MLME_Assignment_2025EM1200253_MOHAMMED_NOMAN_RAZVI.pdf'")
    
    print("\nOption 2: Online converter (Easy):")
    print("   1. Go to: https://md2pdf.netlify.app/")
    print("   2. Copy content from CUSTOMIZED_REPORT_2025EM1200253.md")
    print("   3. Paste and download as PDF")
    
    print("\nOption 3: Google Docs (Reliable):")
    print("   1. Copy content from CUSTOMIZED_REPORT_2025EM1200253.md")
    print("   2. Paste into Google Docs")
    print("   3. File → Download → PDF")
    
    print("\nOption 4: Submit text file (Last resort):")
    print(f"   1. Submit {txt_file} instead")
    print("   2. Include note that PDF conversion failed")
    print("   3. All content is identical")
    
    # Create HTML version as backup
    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>MLME Assignment - MOHAMMED NOMAN RAZVI</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }}
        h1, h2, h3 {{ color: #2c3e50; }}
        .header {{ text-align: center; border-bottom: 2px solid #3498db; padding-bottom: 20px; margin-bottom: 30px; }}
        .student-info {{ background: #f8f9fa; padding: 15px; border-left: 4px solid #3498db; margin: 20px 0; }}
        pre {{ background: #f4f4f4; padding: 15px; border-radius: 5px; overflow-x: auto; }}
        @media print {{ body {{ margin: 0.5in; }} .no-print {{ display: none; }} }}
    </style>
</head>
<body>
    <div class="header">
        <h1>PRODUCTION FRAUD DETECTION SYSTEM</h1>
        <h2>BITS Pilani - Machine Learning Model Engineering</h2>
    </div>
    
    <div class="student-info">
        <p><strong>Student ID:</strong> 2025EM1200253</p>
        <p><strong>Student Name:</strong> MOHAMMED NOMAN RAZVI</p>
        <p><strong>Submission Date:</strong> 22 November 2026</p>
        <p><strong>GitHub Repository:</strong> https://github.com/noman55/fraud-detection-system</p>
    </div>
    
    <div class="no-print">
        <p><strong>Note:</strong> This is an HTML version. Please print to PDF using:</p>
        <ul>
            <li>Chrome/Edge: Right-click → Print → Save as PDF</li>
            <li>Firefox: File → Print → Print to File (PDF)</li>
            <li>Safari: File → Export as PDF</li>
        </ul>
    </div>
    
    <div>
        <h2>Complete Report Content</h2>
        <p>The complete 25-page report is available in:</p>
        <ul>
            <li><strong>CUSTOMIZED_REPORT_2025EM1200253.md</strong> - Markdown version</li>
            <li><strong>MLME_Assignment_2025EM1200253_MOHAMMED_NOMAN_RAZVI.txt</strong> - Plain text version</li>
            <li><strong>GitHub Repository:</strong> All source code and documentation</li>
        </ul>
        
        <h3>Key Submission Files:</h3>
        <pre>
1. PDF Report: MLME_Assignment_2025EM1200253_MOHAMMED_NOMAN_RAZVI.pdf (this file)
2. GitHub Repository: https://github.com/noman55/fraud-detection-system
3. Complete codebase with:
   • Data pipeline (leakage-free preprocessing)
   • Random Forest model (class weighting for imbalance)
   • FastAPI production system
   • Performance benchmarks
   • Test suite
   • Business impact analysis
        </pre>
        
        <h3>For PDF Conversion:</h3>
        <p>Please open <strong>CUSTOMIZED_REPORT_2025EM1200253.md</strong> and convert to PDF using:</p>
        <ol>
            <li>VS Code with Markdown PDF extension</li>
            <li>Online converter at https://md2pdf.netlify.app/</li>
            <li>Google Docs export feature</li>
        </ol>
    </div>
</body>
</html>
"""
    
    html_file = "submission_html_version.html"
    with open(html_file, "w") as f:
        f.write(html_content)
    
    print(f"\n📄 Created HTML version: {html_file}")
    print("   Open in browser and print to PDF")
    
    return False

def main():
    """Main function to create PDF."""
    print("=" * 60)
    print("PDF Creation for BITS Assignment Submission")
    print("=" * 60)
    
    print("\n🎓 Student: MOHAMMED NOMAN RAZVI (2025EM1200253)")
    
    # Check if we already have a PDF
    pdf_path = Path("MLME_Assignment_2025EM1200253_MOHAMMED_NOMAN_RAZVI.pdf")
    if pdf_path.exists():
        print(f"✅ PDF already exists: {pdf_path}")
        print("   You can submit this file directly")
        return True
    
    # Try to create PDF
    success = create_simple_pdf()
    
    if success:
        print("\n🎉 PDF READY FOR SUBMISSION!")
        print(f"   File: MLME_Assignment_2025EM1200253_MOHAMMED_NOMAN_RAZVI.pdf")
        print("   Next: Upload to BITS LMS")
    else:
        print("\n🔧 MANUAL PDF CREATION REQUIRED")
        print("   Follow one of the options above")
        print("   All content is ready in CUSTOMIZED_REPORT_2025EM1200253.md")
    
    return success

if __name__ == "__main__":
    main()