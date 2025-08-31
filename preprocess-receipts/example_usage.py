#!/usr/bin/env python3
"""
Example usage of the complete receipt processing pipeline.
"""

import os
from pathlib import Path
import json


def setup_example():
    """Set up example directories and files."""
    # Create directories
    dirs = ['receipt_images', 'output', 'reports']
    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)
    
    # Create sample merchants file if it doesn't exist
    if not Path('merchants.json').exists():
        print("Creating merchants.json...")
        os.system('python extract_receipt_info.py --create-merchants')
    
    print("✓ Setup complete")


def example_single_receipt():
    """Example: Process a single receipt."""
    print("\n" + "="*60)
    print("EXAMPLE 1: Process Single Receipt")
    print("="*60)
    
    # Assuming you have a receipt image
    receipt_image = "receipt_images/receipt-1.png"
    
    if Path(receipt_image).exists():
        # Process with complete workflow
        cmd = f"python complete_workflow.py {receipt_image} -o output/"
        print(f"\nRunning: {cmd}")
        os.system(cmd)
        
        # Show extracted information
        report_file = "output/extraction_report.json"
        if Path(report_file).exists():
            with open(report_file, 'r') as f:
                data = json.load(f)
                result = data['results'][0]
                print(f"\nExtracted Information:")
                print(f"  Merchant: {result['merchant']} ({result['merchant_confidence']:.0%} confidence)")
                print(f"  Amount: {result['amount']} {result['currency']}")
    else:
        print(f"Please add a receipt image to {receipt_image}")


def example_batch_processing():
    """Example: Process multiple receipts."""
    print("\n" + "="*60)
    print("EXAMPLE 2: Batch Process Receipts")
    print("="*60)
    
    # Process all images in directory
    cmd = "python complete_workflow.py receipt_images/ -o output/"
    print(f"\nRunning: {cmd}")
    os.system(cmd)


def example_compare_methods():
    """Example: Compare different binarization methods."""
    print("\n" + "="*60)
    print("EXAMPLE 3: Compare Binarization Methods")
    print("="*60)
    
    receipt_image = "receipt_images/receipt-1.png"
    
    if Path(receipt_image).exists():
        cmd = f"python batch_process_receipts.py compare {receipt_image}"
        print(f"\nRunning: {cmd}")
        os.system(cmd)
    else:
        print(f"Please add a receipt image to {receipt_image}")


def example_analyze_results():
    """Example: Analyze extraction results."""
    print("\n" + "="*60)
    print("EXAMPLE 4: Analyze Extraction Results")
    print("="*60)
    
    report_file = "output/extraction_report.json"
    
    if Path(report_file).exists():
        cmd = f"python analyze_extraction.py {report_file} -o reports/analysis.txt"
        print(f"\nRunning: {cmd}")
        os.system(cmd)
        
        # Show summary
        with open(report_file, 'r') as f:
            data = json.load(f)
            print(f"\nSummary:")
            print(f"  Total receipts: {data['total_receipts']}")
            print(f"  Successful: {data['successful']}")
            print(f"  Total amount: {data['total_amount']:.2f}")
    else:
        print("No extraction results found. Run batch processing first.")


def example_improve_merchants():
    """Example: Improve merchants list based on results."""
    print("\n" + "="*60)
    print("EXAMPLE 5: Improve Merchants List")
    print("="*60)
    
    report_file = "output/extraction_report.json"
    
    if Path(report_file).exists():
        cmd = f"python improve_merchants.py -r {report_file} -t 0.7"
        print(f"\nRunning: {cmd}")
        print("This will interactively help you improve the merchants list.")
        os.system(cmd)
    else:
        print("No extraction results found. Run batch processing first.")


def example_extract_from_text():
    """Example: Extract from already OCR'd text files."""
    print("\n" + "="*60)
    print("EXAMPLE 6: Extract from Text Files")
    print("="*60)
    
    text_dir = "processed_receipts"
    
    if Path(text_dir).exists():
        cmd = f"python extract_receipt_info.py {text_dir}/ -o reports/text_extraction.json"
        print(f"\nRunning: {cmd}")
        os.system(cmd)
    else:
        print(f"No text files found in {text_dir}")


def show_complete_workflow():
    """Show the complete workflow from start to finish."""
    print("\n" + "="*60)
    print("COMPLETE RECEIPT PROCESSING WORKFLOW")
    print("="*60)
    
    print("""
1. SETUP
   - Create merchants.json with known merchant names
   - Organize receipt images in a directory

2. PROCESS RECEIPTS
   - Preprocess images (denoise, enhance, binarize)
   - Run OCR to extract text
   - Extract merchant names and amounts

3. ANALYZE RESULTS
   - Review extraction accuracy
   - Identify failed extractions
   - Get improvement suggestions

4. IMPROVE ACCURACY
   - Add missing merchants to the list
   - Add merchant name variations
   - Adjust extraction patterns if needed

5. REPROCESS
   - Run extraction again with improved data
   - Compare results

Commands:
---------
# Initial setup
python extract_receipt_info.py --create-merchants

# Process receipts
python complete_workflow.py receipt_images/ -o output/

# Analyze results
python analyze_extraction.py output/extraction_report.json

# Improve merchants
python improve_merchants.py -r output/extraction_report.json

# Compare methods
python batch_process_receipts.py compare receipt.png
""")


def main():
    print("RECEIPT PROCESSING PIPELINE - EXAMPLES")
    print("="*60)
    
    # Setup
    setup_example()
    
    # Show workflow
    show_complete_workflow()
    
    # Run examples
    while True:
        print("\n" + "-"*60)
        print("Select an example to run:")
        print("1. Process single receipt")
        print("2. Batch process receipts")
        print("3. Compare binarization methods")
        print("4. Analyze extraction results")
        print("5. Improve merchants list")
        print("6. Extract from text files")
        print("0. Exit")
        
        choice = input("\nEnter choice (0-6): ").strip()
        
        if choice == '0':
            break
        elif choice == '1':
            example_single_receipt()
        elif choice == '2':
            example_batch_processing()
        elif choice == '3':
            example_compare_methods()
        elif choice == '4':
            example_analyze_results()
        elif choice == '5':
            example_improve_merchants()
        elif choice == '6':
            example_extract_from_text()
        else:
            print("Invalid choice")
        
        input("\nPress Enter to continue...")


if __name__ == "__main__":
    main()