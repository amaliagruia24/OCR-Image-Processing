#!/usr/bin/env python3
"""
Batch process multiple receipt images for Tesseract OCR.
"""

import os
import glob
from pathlib import Path
import argparse
from preprocess_receipts import ReceiptPreprocessor
import cv2
import pytesseract
import json
from datetime import datetime


def process_receipt_folder(input_folder: str, output_folder: str, 
                         extract_text: bool = False,
                         binarization_method: str = 'otsu'):
    """
    Process all PNG receipt images in a folder.
    
    Args:
        input_folder: Folder containing receipt images
        output_folder: Folder to save processed images
        extract_text: Whether to extract text using OCR
        binarization_method: Method for binarization
    """
    # Create output folder if it doesn't exist
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # Create preprocessor
    preprocessor = ReceiptPreprocessor()
    
    # Find all PNG files
    image_files = glob.glob(os.path.join(input_folder, "*.png"))
    image_files.extend(glob.glob(os.path.join(input_folder, "*.jpg")))
    image_files.extend(glob.glob(os.path.join(input_folder, "*.jpeg")))
    
    if not image_files:
        print(f"No image files found in {input_folder}")
        return
    
    results = []
    
    print(f"Found {len(image_files)} images to process")
    
    for i, image_path in enumerate(image_files, 1):
        filename = os.path.basename(image_path)
        print(f"\nProcessing {i}/{len(image_files)}: {filename}")
        
        try:
            # Generate output filename
            name_without_ext = os.path.splitext(filename)[0]
            output_path = os.path.join(output_folder, f"{name_without_ext}_processed.png")
            
            # Process image
            processed_image = preprocessor.process_receipt(
                image_path, 
                output_path,
                binarization_method=binarization_method
            )
            
            result = {
                "filename": filename,
                "processed_path": output_path,
                "status": "success"
            }
            
            # Extract text if requested
            if extract_text:
                try:
                    # Configure Tesseract for receipts
                    custom_config = r'--oem 3 --psm 4'  # PSM 4: single column of variable sizes
                    text = pytesseract.image_to_string(processed_image, config=custom_config)
                    
                    # Save text to file
                    text_path = os.path.join(output_folder, f"{name_without_ext}_text.txt")
                    with open(text_path, 'w', encoding='utf-8') as f:
                        f.write(text)
                    
                    result["text_path"] = text_path
                    result["text_preview"] = text[:200] + "..." if len(text) > 200 else text
                    
                    print(f"  - Text extracted and saved to: {text_path}")
                    
                except Exception as e:
                    result["ocr_error"] = str(e)
                    print(f"  - OCR Error: {e}")
            
            results.append(result)
            
        except Exception as e:
            print(f"  - Error processing {filename}: {e}")
            results.append({
                "filename": filename,
                "status": "error",
                "error": str(e)
            })
    
    # Save processing report
    report_path = os.path.join(output_folder, "processing_report.json")
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "input_folder": input_folder,
            "output_folder": output_folder,
            "total_images": len(image_files),
            "successful": sum(1 for r in results if r["status"] == "success"),
            "failed": sum(1 for r in results if r["status"] == "error"),
            "results": results
        }, f, indent=2)
    
    print(f"\nProcessing complete! Report saved to: {report_path}")
    print(f"Successfully processed: {sum(1 for r in results if r['status'] == 'success')}/{len(image_files)}")


def compare_preprocessing_methods(image_path: str, output_folder: str):
    """
    Compare different preprocessing methods on a single image.
    """
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    preprocessor = ReceiptPreprocessor()
    
    methods = {
        'otsu': 'Otsu Thresholding',
        'adaptive': 'Adaptive Thresholding',
        'sauvola': 'Sauvola Thresholding'
    }
    
    filename = os.path.basename(image_path)
    name_without_ext = os.path.splitext(filename)[0]
    
    comparison_results = {}
    
    for method_key, method_name in methods.items():
        print(f"\nTesting {method_name}...")
        
        try:
            # Process with this method
            output_path = os.path.join(output_folder, f"{name_without_ext}_{method_key}.png")
            processed = preprocessor.process_receipt(
                image_path,
                output_path,
                binarization_method=method_key
            )
            
            # Run OCR
            custom_config = r'--oem 3 --psm 4'
            text = pytesseract.image_to_string(processed, config=custom_config)
            
            # Calculate confidence
            data = pytesseract.image_to_data(processed, output_type=pytesseract.Output.DICT, config=custom_config)
            confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            
            comparison_results[method_key] = {
                "method": method_name,
                "output_path": output_path,
                "text_length": len(text),
                "avg_confidence": avg_confidence,
                "text_preview": text[:200] + "..." if len(text) > 200 else text
            }
            
            print(f"  - Average confidence: {avg_confidence:.2f}%")
            print(f"  - Text length: {len(text)} characters")
            
        except Exception as e:
            print(f"  - Error: {e}")
            comparison_results[method_key] = {
                "method": method_name,
                "error": str(e)
            }
    
    # Save comparison report
    report_path = os.path.join(output_folder, f"{name_without_ext}_comparison.json")
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(comparison_results, f, indent=2)
    
    print(f"\nComparison complete! Report saved to: {report_path}")
    
    # Find best method
    best_method = max(
        (k for k, v in comparison_results.items() if 'avg_confidence' in v),
        key=lambda k: comparison_results[k]['avg_confidence'],
        default=None
    )
    
    if best_method:
        print(f"\nBest method: {comparison_results[best_method]['method']} "
              f"(confidence: {comparison_results[best_method]['avg_confidence']:.2f}%)")


def main():
    parser = argparse.ArgumentParser(
        description="Batch process receipt images for Tesseract OCR"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Batch process command
    batch_parser = subparsers.add_parser('batch', help='Process multiple receipts')
    batch_parser.add_argument('input_folder', help='Folder containing receipt images')
    batch_parser.add_argument('-o', '--output', default='processed_receipts',
                            help='Output folder (default: processed_receipts)')
    batch_parser.add_argument('--ocr', action='store_true',
                            help='Extract text using OCR')
    batch_parser.add_argument('--method', choices=['otsu', 'adaptive', 'sauvola'],
                            default='otsu', help='Binarization method')
    
    # Compare methods command
    compare_parser = subparsers.add_parser('compare', help='Compare preprocessing methods')
    compare_parser.add_argument('image', help='Path to receipt image')
    compare_parser.add_argument('-o', '--output', default='comparison_results',
                              help='Output folder (default: comparison_results)')
    
    args = parser.parse_args()
    
    if args.command == 'batch':
        process_receipt_folder(
            args.input_folder,
            args.output,
            extract_text=args.ocr,
            binarization_method=args.method
        )
    elif args.command == 'compare':
        compare_preprocessing_methods(args.image, args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()