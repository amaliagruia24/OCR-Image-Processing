#!/usr/bin/env python3
"""
Complete workflow: Process receipt images and extract merchant/amount information.
"""

import argparse
from pathlib import Path
import json
from datetime import datetime
from preprocess_receipts import ReceiptPreprocessor
from extract_receipt_info import ReceiptInfoExtractor, create_merchants_file
import pytesseract
import cv2


def process_and_extract(image_path: str, output_dir: str = "output",
                       binarization_method: str = 'otsu',
                       merchants_file: str = "merchants.json") -> dict:
    """
    Complete pipeline: preprocess, OCR, and extract information.
    """
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Initialize components
    preprocessor = ReceiptPreprocessor()
    extractor = ReceiptInfoExtractor(merchants_file)
    
    # Get filename without extension
    filename = Path(image_path).stem
    
    # Step 1: Preprocess image
    print(f"Processing {image_path}...")
    processed_image_path = str(Path(output_dir) / f"{filename}_processed.png")
    processed_image = preprocessor.process_receipt(
        image_path,
        processed_image_path,
        binarization_method=binarization_method
    )
    
    # Step 2: Run OCR
    print("Running OCR...")
    custom_config = r'--oem 3 --psm 4'
    text = pytesseract.image_to_string(processed_image, config=custom_config)
    
    # Save OCR text
    text_path = str(Path(output_dir) / f"{filename}_text.txt")
    with open(text_path, 'w', encoding='utf-8') as f:
        f.write(text)
    
    # Step 3: Extract information
    print("Extracting merchant and amount...")
    info = extractor.extract_from_file(text_path)
    
    # Compile results
    result = {
        "original_image": image_path,
        "processed_image": processed_image_path,
        "ocr_text_file": text_path,
        "merchant": info.merchant,
        "merchant_confidence": round(info.merchant_confidence, 3),
        "amount": info.amount,
        "currency": info.currency,
        "amount_text": info.amount_text,
        "ocr_text_preview": text[:200] + "..." if len(text) > 200 else text
    }
    
    return result


def batch_process_and_extract(input_dir: str, output_dir: str = "output",
                            binarization_method: str = 'otsu',
                            merchants_file: str = "merchants.json") -> list:
    """
    Process multiple receipt images and extract information.
    """
    results = []
    
    # Find all image files
    image_extensions = ['*.png', '*.jpg', '*.jpeg']
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(input_dir).glob(ext))
    
    if not image_files:
        print(f"No image files found in {input_dir}")
        return results
    
    print(f"Found {len(image_files)} images to process")
    
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing {image_path.name}")
        
        try:
            result = process_and_extract(
                str(image_path),
                output_dir,
                binarization_method,
                merchants_file
            )
            results.append(result)
            
            # Display extracted info
            print(f"  ✓ Merchant: {result['merchant']} ({result['merchant_confidence']:.0%} confidence)")
            print(f"  ✓ Amount: {result['amount']:.2f} {result['currency']}")
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
            results.append({
                "original_image": str(image_path),
                "error": str(e)
            })
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Complete receipt processing pipeline: preprocess, OCR, and extract information"
    )
    
    parser.add_argument("input", help="Image file or directory")
    parser.add_argument("-o", "--output", default="output",
                       help="Output directory (default: output)")
    parser.add_argument("-m", "--merchants", default="merchants.json",
                       help="Merchants JSON file (default: merchants.json)")
    parser.add_argument("--method", choices=['otsu', 'adaptive', 'sauvola'],
                       default='otsu', help="Binarization method")
    parser.add_argument("--create-merchants", action="store_true",
                       help="Create sample merchants.json file")
    
    args = parser.parse_args()
    
    # Create merchants file if requested
    if args.create_merchants:
        create_merchants_file(args.merchants)
        return
    
    # Check if merchants file exists
    if not Path(args.merchants).exists():
        print(f"Merchants file {args.merchants} not found. Creating default...")
        create_merchants_file(args.merchants)
    
    # Process input
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single file
        result = process_and_extract(
            str(input_path),
            args.output,
            args.method,
            args.merchants
        )
        results = [result]
        
        # Display individual result for single file
        print("\n" + "="*50)
        print("EXTRACTION RESULTS")
        print("="*50)
        print(f"File: {Path(result['original_image']).name}")
        print(f"Merchant: {result['merchant']}")
        print(f"Confidence: {result['merchant_confidence']:.0%}")
        print(f"Amount: {result['amount']:.2f} {result['currency']}")
        if result['amount_text']:
            print(f"Matched text: '{result['amount_text']}'")
        print("="*50)
        
    elif input_path.is_dir():
        # Directory
        results = batch_process_and_extract(
            str(input_path),
            args.output,
            args.method,
            args.merchants
        )
    else:
        print(f"Error: {args.input} is not a valid file or directory")
        return
    
    # Save summary report
    report_path = Path(args.output) / "extraction_report.json"
    report = {
        "processing_date": datetime.now().isoformat(),
        "total_receipts": len(results),
        "successful": sum(1 for r in results if "error" not in r),
        "failed": sum(1 for r in results if "error" in r),
        "total_amount": sum(r.get("amount", 0) for r in results),
        "results": results
    }
    
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # Display summary
    print("\n" + "="*50)
    print("PROCESSING COMPLETE")
    print("="*50)
    print(f"Total receipts: {report['total_receipts']}")
    print(f"Successful: {report['successful']}")
    print(f"Failed: {report['failed']}")
    print(f"Total amount: {report['total_amount']:.2f}")
    print(f"\nFull report saved to: {report_path}")


if __name__ == "__main__":
    main()