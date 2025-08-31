#!/usr/bin/env python3
"""
Improve merchants list based on extraction results and user input.
"""

import json
import argparse
from pathlib import Path
from difflib import get_close_matches
from typing import List, Dict


class MerchantImprover:
    """Help improve the merchants list based on extraction results."""
    
    def __init__(self, merchants_file: str = "merchants.json"):
        self.merchants_file = merchants_file
        self.merchants = self.load_merchants()
    
    def load_merchants(self) -> List[str]:
        """Load current merchants list."""
        try:
            with open(self.merchants_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get('merchants', [])
        except FileNotFoundError:
            return []
    
    def save_merchants(self):
        """Save updated merchants list."""
        data = {'merchants': sorted(list(set(self.merchants)))}
        with open(self.merchants_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def find_similar_merchants(self, name: str, n: int = 3) -> List[str]:
        """Find similar merchant names in the list."""
        return get_close_matches(name, self.merchants, n=n, cutoff=0.6)
    
    def add_merchant_interactive(self, extracted_name: str, confidence: float):
        """Interactively add or map a merchant."""
        print(f"\nExtracted: '{extracted_name}' (confidence: {confidence:.2%})")
        
        # Find similar merchants
        similar = self.find_similar_merchants(extracted_name)
        
        if similar:
            print("Similar merchants found:")
            for i, merchant in enumerate(similar, 1):
                print(f"  {i}. {merchant}")
            print(f"  {len(similar)+1}. Add as new merchant")
            print(f"  {len(similar)+2}. Skip")
            
            choice = input("Select option: ").strip()
            
            try:
                choice_num = int(choice)
                if 1 <= choice_num <= len(similar):
                    # User selected existing merchant
                    print(f"Mapped to: {similar[choice_num-1]}")
                    return similar[choice_num-1]
                elif choice_num == len(similar) + 1:
                    # Add as new
                    correct_name = input(f"Enter correct name (or press Enter for '{extracted_name}'): ").strip()
                    if not correct_name:
                        correct_name = extracted_name
                    self.merchants.append(correct_name)
                    print(f"Added: {correct_name}")
                    return correct_name
            except ValueError:
                pass
        else:
            print("No similar merchants found.")
            action = input("Add as new merchant? (y/n): ").strip().lower()
            if action == 'y':
                correct_name = input(f"Enter correct name (or press Enter for '{extracted_name}'): ").strip()
                if not correct_name:
                    correct_name = extracted_name
                self.merchants.append(correct_name)
                print(f"Added: {correct_name}")
                return correct_name
        
        return None
    
    def process_extraction_results(self, results_file: str, threshold: float = 0.7):
        """Process extraction results to find merchants to add."""
        with open(results_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        results = data.get('results', [])
        
        # Find low confidence merchants
        low_confidence = []
        for result in results:
            confidence = result.get('merchant_confidence', 0)
            if confidence < threshold and confidence > 0:
                merchant = result.get('merchant', '')
                if merchant and merchant != 'Unknown Merchant':
                    low_confidence.append({
                        'name': merchant,
                        'confidence': confidence,
                        'file': result.get('filename', result.get('original_image', ''))
                    })
        
        if not low_confidence:
            print("No low confidence merchants found!")
            return
        
        print(f"\nFound {len(low_confidence)} low confidence merchants (< {threshold:.0%})")
        print("Let's review them to improve the merchants list.\n")
        
        # Process each unique merchant
        processed = set()
        updates_made = 0
        
        for item in low_confidence:
            merchant_name = item['name']
            
            # Skip if already processed
            if merchant_name.upper() in processed:
                continue
            
            processed.add(merchant_name.upper())
            
            # Show context
            print(f"\nFile: {item['file']}")
            result = self.add_merchant_interactive(merchant_name, item['confidence'])
            
            if result:
                updates_made += 1
        
        # Save updates
        if updates_made > 0:
            self.save_merchants()
            print(f"\n✓ Updated merchants list with {updates_made} changes")
        else:
            print("\n✓ No changes made to merchants list")
    
    def add_merchant_variations(self, base_name: str):
        """Add common variations of a merchant name."""
        variations = []
        
        # Common variations
        if " & " in base_name:
            # Add variation with 8 instead of &
            variations.append(base_name.replace(" & ", " 8 "))
            variations.append(base_name.replace(" & ", " B "))
        
        # Add without location suffixes
        for suffix in [" AFI", " Mall", " Store", " Shop", " Outlet"]:
            if base_name.endswith(suffix):
                variations.append(base_name[:-len(suffix)].strip())
        
        # Add with common location suffixes
        if not any(base_name.endswith(suffix) for suffix in [" AFI", " Mall", " Store"]):
            variations.append(f"{base_name} AFI")
        
        print(f"\nBase merchant: {base_name}")
        print("Suggested variations:")
        for i, var in enumerate(variations, 1):
            print(f"  {i}. {var}")
        
        selected = input("Select variations to add (comma-separated numbers, or 'all'): ").strip()
        
        if selected.lower() == 'all':
            self.merchants.extend(variations)
            print(f"Added {len(variations)} variations")
        else:
            try:
                indices = [int(x.strip()) - 1 for x in selected.split(',')]
                added = 0
                for idx in indices:
                    if 0 <= idx < len(variations):
                        self.merchants.append(variations[idx])
                        added += 1
                print(f"Added {added} variations")
            except ValueError:
                print("Invalid input, no variations added")
    
    def import_from_csv(self, csv_file: str):
        """Import merchants from a CSV file."""
        import csv
        
        added = 0
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if row and row[0].strip():
                    merchant = row[0].strip()
                    if merchant not in self.merchants:
                        self.merchants.append(merchant)
                        added += 1
        
        if added > 0:
            self.save_merchants()
            print(f"✓ Added {added} new merchants from {csv_file}")
        else:
            print("No new merchants found in CSV file")


def main():
    parser = argparse.ArgumentParser(
        description="Improve merchants list based on extraction results"
    )
    
    parser.add_argument("-m", "--merchants", default="merchants.json",
                       help="Merchants JSON file to update")
    parser.add_argument("-r", "--results", help="Extraction results JSON file")
    parser.add_argument("-t", "--threshold", type=float, default=0.7,
                       help="Confidence threshold for review (default: 0.7)")
    parser.add_argument("--add", help="Add a single merchant interactively")
    parser.add_argument("--add-variations", help="Add variations of a merchant")
    parser.add_argument("--import-csv", help="Import merchants from CSV file")
    parser.add_argument("--list", action="store_true", help="List current merchants")
    
    args = parser.parse_args()
    
    improver = MerchantImprover(args.merchants)
    
    if args.list:
        print(f"\nCurrent merchants ({len(improver.merchants)}):")
        for merchant in sorted(improver.merchants):
            print(f"  - {merchant}")
    
    elif args.add:
        improver.merchants.append(args.add)
        improver.save_merchants()
        print(f"✓ Added: {args.add}")
    
    elif args.add_variations:
        improver.add_merchant_variations(args.add_variations)
        improver.save_merchants()
    
    elif args.import_csv:
        improver.import_from_csv(args.import_csv)
    
    elif args.results:
        improver.process_extraction_results(args.results, args.threshold)
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()