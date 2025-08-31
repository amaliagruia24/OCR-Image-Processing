#!/usr/bin/env python3
"""
Test script for receipt information extraction.
"""

from extract_receipt_info import ReceiptInfoExtractor, create_merchants_file
from pathlib import Path


def test_single_receipt():
    """Test extraction on a single receipt."""
    # Create merchants file if it doesn't exist
    if not Path("merchants.json").exists():
        create_merchants_file()
    
    # Initialize extractor
    extractor = ReceiptInfoExtractor()
    
    # Test with receipt-3_text.txt
    test_file = "processed_receipts/receipt-3_text.txt"
    
    if Path(test_file).exists():
        info = extractor.extract_from_file(test_file)
        
        print("Test Results for receipt-3_text.txt:")
        print(f"Merchant: {info.merchant} (confidence: {info.merchant_confidence:.2%})")
        print(f"Amount: {info.amount:.2f} {info.currency}")
        print(f"Matched text: '{info.amount_text}'")
        
        # Test the fuzzy matching
        print("\nFuzzy Matching Test:")
        test_strings = [
            "BATH 8 BODY WoRKs AFI",
            "BATH & BODY WORKS AFI",
            "BATH B BODY WORKS AFI"
        ]
        
        for test_str in test_strings:
            score = extractor.merchant_matcher.fuzzy_match(test_str, "Bath & Body Works AFI")
            print(f"'{test_str}' -> 'Bath & Body Works AFI': {score:.2%}")
    else:
        print(f"Test file {test_file} not found")


def test_amount_extraction():
    """Test amount extraction patterns."""
    from extract_receipt_info import AmountExtractor
    
    extractor = AmountExtractor()
    
    test_cases = [
        "SUBTOTAL LEI 227,50",
        "TOTAL: 150.99",
        "SUMA TOTALA: 89,90",
        "DE PLATA: 45.50 LEI",
        "TOTAL GENERAL 1234,56",
        "Some text\nSUBTOTAL LEI 227,50\nMore text"
    ]
    
    print("\nAmount Extraction Tests:")
    print("-" * 50)
    
    for test in test_cases:
        amount, text, currency = extractor.extract_amount(test)
        print(f"Input: '{test}'")
        print(f"  -> Amount: {amount}, Currency: {currency}")
        print()


if __name__ == "__main__":
    print("Testing Receipt Information Extraction\n")
    test_single_receipt()
    print("\n" + "="*50 + "\n")
    test_amount_extraction()