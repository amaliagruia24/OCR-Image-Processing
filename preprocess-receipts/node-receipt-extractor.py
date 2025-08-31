#!/usr/bin/env python3
"""
API wrapper for receipt extraction - designed to be called from Node.js
"""

import sys
import json
import tempfile
import os
from pathlib import Path
from preprocess_receipts import ReceiptPreprocessor
from extract_receipt_info import ReceiptInfoExtractor
import pytesseract
import base64
import argparse


def process_image_file(image_path: str, merchants_file: str = "merchants.json") -> dict:
    """Process a receipt image file and return extraction results."""
    try:
        # If merchants_file is not provided or doesn't exist, use default path
        if merchants_file is None or not os.path.exists(merchants_file):
            # Look for merchants.json in the same directory as this script
            script_dir = os.path.dirname(os.path.abspath(__file__))
            merchants_file = os.path.join(script_dir, "merchants.json")
        # Initialize components
        preprocessor = ReceiptPreprocessor()
        extractor = ReceiptInfoExtractor(merchants_file)
        
        # Create temp directory for processing
        with tempfile.TemporaryDirectory() as temp_dir:
            # Preprocess image
            processed_image = preprocessor.process_receipt(
                image_path,
                binarization_method='otsu'
            )
            
            # Run OCR
            custom_config = r'--oem 3 --psm 4'
            text = pytesseract.image_to_string(processed_image, config=custom_config)
            
            # Save text temporarily
            text_file = os.path.join(temp_dir, "temp_text.txt")
            with open(text_file, 'w', encoding='utf-8') as f:
                f.write(text)
            
            # Extract information
            info = extractor.extract_from_file(text_file)
            
            return {
                "success": True,
                "data": {
                    "merchant": info.merchant,
                    "merchant_confidence": round(info.merchant_confidence, 3),
                    "amount": info.amount,
                    "currency": info.currency,
                    "amount_text": info.amount_text,
                    "ocr_text": text[:500] + "..." if len(text) > 500 else text
                }
            }
            
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def process_base64_image(base64_data: str, merchants_file: str = "merchants.json") -> dict:
    """Process a base64 encoded image."""
    try:
        # Decode base64 to image file
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as temp_file:
            # Remove data URL prefix if present
            if ',' in base64_data:
                base64_data = base64_data.split(',')[1]
            
            image_data = base64.b64decode(base64_data)
            temp_file.write(image_data)
            temp_file_path = temp_file.name
        
        # Process the image
        result = process_image_file(temp_file_path, merchants_file)
        
        # Clean up temp file
        os.unlink(temp_file_path)
        
        return result
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Base64 decode error: {str(e)}"
        }


def main():
    parser = argparse.ArgumentParser(description="API wrapper for receipt extraction")
    parser.add_argument("--image", help="Path to image file")
    parser.add_argument("--base64", help="Base64 encoded image data")
    parser.add_argument("--merchants", default="merchants.json", help="Merchants file")
    
    args = parser.parse_args()
    
    if args.image:
        result = process_image_file(args.image, args.merchants)
    elif args.base64:
        result = process_base64_image(args.base64, args.merchants)
    else:
        result = {
            "success": False,
            "error": "No image provided. Use --image or --base64"
        }
    
    # Output JSON result
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()