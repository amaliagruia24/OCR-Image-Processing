#!/usr/bin/env python3
"""
Extract merchant names and amounts from OCR-processed receipt text files.
Uses fuzzy matching for merchant identification and pattern matching for amounts.
"""

import re
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from difflib import SequenceMatcher
import argparse
from dataclasses import dataclass
from datetime import datetime


@dataclass
class ReceiptInfo:
    """Store extracted receipt information."""
    merchant: str
    merchant_confidence: float
    amount: float
    amount_text: str
    currency: str
    filename: str
    

class MerchantMatcher:
    """Handles merchant name matching with fuzzy logic."""
    
    def __init__(self, merchants_file: str = "merchants.json"):
        """Initialize with a list of known merchants."""
        self.merchants = self.load_merchants(merchants_file)
        
    def load_merchants(self, filepath: str) -> List[str]:
        """Load merchant names from JSON file."""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get('merchants', [])
        except FileNotFoundError:
            print(f"Warning: {filepath} not found. Using default merchants.")
            return self.get_default_merchants()
    
    def get_default_merchants(self) -> List[str]:
        """Return default list of common merchants."""
        return [
            "Bath & Body Works AFI",
            "Bath & Body Works",
            "Zara",
            "Tezenis",
            "L'Oreal",
            "H&M",
            "Carrefour",
            "Kaufland",
            "Lidl",
            "Mega Image",
            "Auchan",
            "Decathlon",
            "IKEA",
            "Media Galaxy",
            "Altex",
            "eMAG",
            "Starbucks",
            "McDonald's",
            "KFC",
            "Pizza Hut",
            "Subway"
        ]
    
    def fuzzy_match(self, text: str, candidate: str) -> float:
        """Calculate similarity score between two strings."""
        # Convert to uppercase for comparison
        text = text.upper()
        candidate = candidate.upper()
        
        # Direct substring match gets high score
        if candidate in text or text in candidate:
            return 0.9
        
        # Use SequenceMatcher for fuzzy matching
        return SequenceMatcher(None, text, candidate).ratio()
    
    def find_merchant(self, text_lines: List[str], threshold: float = 0.7) -> Tuple[str, float]:
        """
        Find the best matching merchant from the text.
        Returns (merchant_name, confidence_score).
        """
        best_match = None
        best_score = 0
        
        # Check first few lines (usually merchant name is at the top)
        search_lines = text_lines[:10] if len(text_lines) > 10 else text_lines
        
        for line in search_lines:
            line = line.strip()
            if len(line) < 3:  # Skip very short lines
                continue
                
            for merchant in self.merchants:
                score = self.fuzzy_match(line, merchant)
                
                # Special handling for common OCR errors
                if "&" in merchant:
                    # Try matching with & replaced by 8 or B
                    alt_line = line.replace("8", "&").replace("B", "&")
                    alt_score = self.fuzzy_match(alt_line, merchant)
                    score = max(score, alt_score)
                
                if score > best_score:
                    best_score = score
                    best_match = merchant
        
        if best_score >= threshold:
            return best_match, best_score
        
        # If no good match, return the first non-empty line as merchant
        for line in search_lines:
            line = line.strip()
            if len(line) > 3:
                return line, 0.5  # Low confidence
        
        return "Unknown Merchant", 0.0


class AmountExtractor:
    """Extract monetary amounts from receipt text."""
    
    def __init__(self):
        # Primary patterns for total amount (excluding TVA)
        self.total_patterns = [
            r'SUBTOTAL\s+(?:LEI\s+)?([\d,\.]+)',
            r'TOTAL\s+(?:LEI\s+)?([\d,\.]+)(?!\s*TVA)',  # TOTAL not followed by TVA
            r'TOTAL:\s*([\d,\.]+)(?!\s*TVA)',
            r'SUMA\s+TOTALA\s*:?\s*([\d,\.]+)',
            r'DE\s+PLATA\s*:?\s*([\d,\.]+)',
            r'TOTAL\s+GENERAL\s*:?\s*([\d,\.]+)',
            # Pattern for amount at end of line with currency
            r'(?:SUBTOTAL|TOTAL)\s+\w+\s+([\d,\.]+)$',
            # Pattern for amount on same line
            r'(?:SUBTOTAL|TOTAL)[^\d]*([\d,\.]+)',
        ]
        
        # Fallback patterns (when no TOTAL/SUBTOTAL found)
        self.fallback_patterns = [
            r'CARD\s+([\d,\.]+)',
            r'CARD\s*:\s*([\d,\.]+)',
            r'PLATA\s+CARD\s*:?\s*([\d,\.]+)',
            r'CARD\s+BANCAR\s*:?\s*([\d,\.]+)',
            r'NUMERAR\s+([\d,\.]+)',
            r'CASH\s+([\d,\.]+)',
        ]
        
        # Patterns to exclude (these are not totals)
        self.exclude_patterns = [
            r'TVA',
            r'TAX',
            r'TAXA',
            r'REST',
            r'RETUR',
            r'DISCOUNT',
            r'REDUCERE',
        ]
        
        # Currency patterns
        self.currency_patterns = {
            'LEI': r'\bLEI\b',
            'RON': r'\bRON\b',
            'EUR': r'\bEUR\b|€',
            'USD': r'\bUSD\b|\$',
            'GBP': r'\bGBP\b|£'
        }
    
    def clean_amount(self, amount_str: str) -> float:
        """Convert amount string to float."""
        # Remove spaces and convert comma to dot
        amount_str = amount_str.replace(' ', '').replace(',', '.')
        try:
            return float(amount_str)
        except ValueError:
            return 0.0
    
    def is_valid_match(self, match_text: str) -> bool:
        """Check if the matched text should be excluded."""
        # Check if any exclude pattern is present
        for pattern in self.exclude_patterns:
            if re.search(pattern, match_text, re.IGNORECASE):
                return False
        return True
    
    def extract_amount(self, text: str) -> Tuple[float, str, str]:
        """
        Extract amount from text.
        Returns (amount, amount_text, currency).
        """
        # First try primary patterns (TOTAL/SUBTOTAL)
        for pattern in self.total_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                # Get context around match to check for exclusions
                start = max(0, match.start() - 20)
                end = min(len(text), match.end() + 20)
                context = text[start:end]
                
                if self.is_valid_match(context):
                    amount_str = match.group(1)
                    amount = self.clean_amount(amount_str)
                    
                    if amount > 0:
                        # Extract currency
                        currency = self.extract_currency(text, match.start())
                        return amount, match.group(0), currency
        
        # If no valid TOTAL/SUBTOTAL found, try fallback patterns (CARD, etc.)
        for pattern in self.fallback_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                amount_str = match.group(1)
                amount = self.clean_amount(amount_str)
                
                if amount > 0:
                    # Extract currency
                    currency = self.extract_currency(text, match.start())
                    return amount, match.group(0), currency
        
        # Last resort: look for largest number that could be a total
        # But exclude numbers that appear near excluded patterns
        number_pattern = r'([\d,\.]+)'
        amounts = []
        
        for match in re.finditer(number_pattern, text):
            # Check context for exclusions
            start = max(0, match.start() - 20)
            end = min(len(text), match.end() + 20)
            context = text[start:end]
            
            if self.is_valid_match(context):
                amount = self.clean_amount(match.group(1))
                if 1 < amount < 100000:  # Reasonable range for receipt totals
                    amounts.append((amount, match.group(0), match.start()))
        
        if amounts:
            # Return the largest amount (likely the total)
            amounts.sort(key=lambda x: x[0], reverse=True)
            amount, amount_text, pos = amounts[0]
            currency = self.extract_currency(text, pos)
            return amount, amount_text, currency
        
        return 0.0, "", "UNKNOWN"
    
    def extract_currency(self, text: str, position: int) -> str:
        """Extract currency near the given position."""
        # Get context around the amount (50 chars before and after)
        start = max(0, position - 50)
        end = min(len(text), position + 50)
        context = text[start:end]
        
        for currency, pattern in self.currency_patterns.items():
            if re.search(pattern, context, re.IGNORECASE):
                return currency
        
        # Default to LEI for Romanian receipts
        return "LEI"

class ReceiptInfoExtractor:
    """Main class to extract information from receipt text files."""
    
    def __init__(self, merchants_file: str = "merchants.json"):
        self.merchant_matcher = MerchantMatcher(merchants_file)
        self.amount_extractor = AmountExtractor()
    
    def extract_from_file(self, filepath: str) -> ReceiptInfo:
        """Extract merchant and amount from a text file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
        
        lines = text.strip().split('\n')
        
        # Extract merchant
        merchant, confidence = self.merchant_matcher.find_merchant(lines)
        
        # Extract amount
        amount, amount_text, currency = self.amount_extractor.extract_amount(text)
        
        return ReceiptInfo(
            merchant=merchant,
            merchant_confidence=confidence,
            amount=amount,
            amount_text=amount_text,
            currency=currency,
            filename=Path(filepath).name
        )
    
    def process_directory(self, directory: str) -> List[ReceiptInfo]:
        """Process all .txt files in a directory."""
        results = []
        txt_files = list(Path(directory).glob("*_text.txt"))
        
        for filepath in txt_files:
            try:
                info = self.extract_from_file(str(filepath))
                results.append(info)
            except Exception as e:
                print(f"Error processing {filepath}: {e}")
        
        return results


def create_merchants_file(filepath: str = "merchants.json"):
    """Create a sample merchants.json file."""
    merchants_data = {
        "merchants": [
            "Bath & Body Works AFI",
            "Bath & Body Works",
            "Zara",
            "Zara Home",
            "Tezenis",
            "Intimissimi",
            "Calzedonia",
            "L'Oreal",
            "Sephora",
            "Douglas",
            "H&M",
            "C&A",
            "Reserved",
            "Peek & Cloppenburg",
            "Carrefour",
            "Carrefour Express",
            "Kaufland",
            "Lidl",
            "Mega Image",
            "Mega Image Shop&Go",
            "Auchan",
            "Cora",
            "Profi",
            "Penny Market",
            "Decathlon",
            "Intersport",
            "Hervis",
            "IKEA",
            "JYSK",
            "Mobexpert",
            "Media Galaxy",
            "Altex",
            "Flanco",
            "eMAG",
            "PC Garage",
            "Starbucks",
            "McDonald's",
            "KFC",
            "Pizza Hut",
            "Subway",
            "Burger King",
            "Taco Bell",
            "Costa Coffee",
            "Ted's Coffee",
            "5 To Go",
            "Farmacia Tei",
            "Farmacia Dona",
            "Catena",
            "Dr. Max",
            "Sensiblu"
        ]
    }
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(merchants_data, f, indent=2, ensure_ascii=False)
    
    print(f"Created {filepath} with {len(merchants_data['merchants'])} merchants")


def main():
    parser = argparse.ArgumentParser(
        description="Extract merchant names and amounts from receipt text files"
    )
    
    # Make input optional by using nargs='?'
    parser.add_argument("input", nargs='?', help="Text file or directory containing text files")
    parser.add_argument("-m", "--merchants", default="merchants.json",
                       help="JSON file with merchant names (default: merchants.json)")
    parser.add_argument("-o", "--output", help="Output JSON file for results")
    parser.add_argument("--create-merchants", action="store_true",
                       help="Create a sample merchants.json file")
    parser.add_argument("--threshold", type=float, default=0.7,
                       help="Matching threshold for merchant names (0-1, default: 0.7)")
    
    args = parser.parse_args()
    
    # Create merchants file if requested
    if args.create_merchants:
        create_merchants_file(args.merchants)
        return
    
    # Check if input is provided when not creating merchants file
    if not args.input:
        parser.error("input is required unless using --create-merchants")
        return
    
    # Initialize extractor
    extractor = ReceiptInfoExtractor(args.merchants)
    
    # Process input
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single file
        results = [extractor.extract_from_file(str(input_path))]
    elif input_path.is_dir():
        # Directory
        results = extractor.process_directory(str(input_path))
    else:
        print(f"Error: {args.input} is not a valid file or directory")
        return
    
    # Display results
    print("\nExtracted Receipt Information:")
    print("-" * 80)
    
    for info in results:
        print(f"\nFile: {info.filename}")
        print(f"Merchant: {info.merchant} (confidence: {info.merchant_confidence:.2%})")
        print(f"Amount: {info.amount:.2f} {info.currency}")
        if info.amount_text:
            print(f"Matched text: '{info.amount_text}'")
    
    # Save results if output specified
    if args.output:
        output_data = {
            "extraction_date": datetime.now().isoformat(),
            "total_files": len(results),
            "results": [
                {
                    "filename": r.filename,
                    "merchant": r.merchant,
                    "merchant_confidence": round(r.merchant_confidence, 3),
                    "amount": r.amount,
                    "currency": r.currency,
                    "amount_text": r.amount_text
                }
                for r in results
            ]
        }
        
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\nResults saved to: {args.output}")
    
    # Summary statistics
    if len(results) > 1:
        print("\nSummary:")
        print(f"Total receipts: {len(results)}")
        print(f"Total amount: {sum(r.amount for r in results):.2f}")
        print(f"Average confidence: {sum(r.merchant_confidence for r in results) / len(results):.2%}")


if __name__ == "__main__":
    main()