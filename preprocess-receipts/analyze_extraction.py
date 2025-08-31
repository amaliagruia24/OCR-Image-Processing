#!/usr/bin/env python3
"""
Analyze extraction results and provide insights for improvement.
"""

import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, List
import re


class ExtractionAnalyzer:
    """Analyze extraction results to identify patterns and improvements."""
    
    def __init__(self, results_file: str):
        """Load extraction results from JSON file."""
        with open(results_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.results = self.data.get('results', [])
    
    def analyze_merchant_confidence(self) -> Dict:
        """Analyze merchant extraction confidence levels."""
        confidences = [r['merchant_confidence'] for r in self.results if 'merchant_confidence' in r]
        
        if not confidences:
            return {}
        
        return {
            'average': sum(confidences) / len(confidences),
            'min': min(confidences),
            'max': max(confidences),
            'low_confidence': sum(1 for c in confidences if c < 0.7),
            'high_confidence': sum(1 for c in confidences if c >= 0.9),
            'distribution': {
                '0-50%': sum(1 for c in confidences if c < 0.5),
                '50-70%': sum(1 for c in confidences if 0.5 <= c < 0.7),
                '70-90%': sum(1 for c in confidences if 0.7 <= c < 0.9),
                '90-100%': sum(1 for c in confidences if c >= 0.9),
            }
        }
    
    def analyze_amounts(self) -> Dict:
        """Analyze extracted amounts."""
        amounts = [(r.get('amount', 0), r.get('currency', 'UNKNOWN')) 
                  for r in self.results if 'amount' in r]
        
        if not amounts:
            return {}
        
        values = [a[0] for a in amounts]
        currencies = [a[1] for a in amounts]
        
        return {
            'total': sum(values),
            'average': sum(values) / len(values),
            'min': min(values),
            'max': max(values),
            'zero_amounts': sum(1 for v in values if v == 0),
            'currency_distribution': dict(Counter(currencies)),
            'amount_ranges': {
                '0-10': sum(1 for v in values if 0 < v <= 10),
                '10-50': sum(1 for v in values if 10 < v <= 50),
                '50-100': sum(1 for v in values if 50 < v <= 100),
                '100-500': sum(1 for v in values if 100 < v <= 500),
                '500+': sum(1 for v in values if v > 500),
            }
        }
    
    def find_extraction_patterns(self) -> Dict:
        """Find common patterns in failed or low-confidence extractions."""
        patterns = {
            'failed_merchants': [],
            'failed_amounts': [],
            'common_ocr_errors': defaultdict(list)
        }
        
        for result in self.results:
            # Low confidence merchants
            if result.get('merchant_confidence', 0) < 0.7:
                patterns['failed_merchants'].append({
                    'file': result.get('filename', result.get('original_image', '')),
                    'extracted': result.get('merchant', ''),
                    'confidence': result.get('merchant_confidence', 0),
                    'preview': result.get('ocr_text_preview', '')[:100]
                })
            
            # Zero or missing amounts
            if result.get('amount', 0) == 0:
                patterns['failed_amounts'].append({
                    'file': result.get('filename', result.get('original_image', '')),
                    'preview': result.get('ocr_text_preview', '')
                })
            
            # Common OCR errors
            text = result.get('ocr_text_preview', '')
            if '8' in text and 'BODY' in text.upper():
                patterns['common_ocr_errors']['& as 8'].append(result.get('filename', ''))
            if 'O' in text and re.search(r'O[\d]', text):
                patterns['common_ocr_errors']['0 as O'].append(result.get('filename', ''))
            if 'I' in text and re.search(r'[\d]I[\d]', text):
                patterns['common_ocr_errors']['1 as I'].append(result.get('filename', ''))
        
        return patterns
    
    def suggest_improvements(self) -> List[str]:
        """Suggest improvements based on analysis."""
        suggestions = []
        
        confidence_analysis = self.analyze_merchant_confidence()
        amount_analysis = self.analyze_amounts()
        patterns = self.find_extraction_patterns()
        
        # Merchant confidence suggestions
        if confidence_analysis.get('average', 0) < 0.8:
            suggestions.append("Consider adding more merchant name variations to merchants.json")
        
        if confidence_analysis.get('low_confidence', 0) > len(self.results) * 0.3:
            suggestions.append("Many receipts have low merchant confidence. Review failed extractions and add missing merchants.")
        
        # Amount extraction suggestions
        if amount_analysis.get('zero_amounts', 0) > len(self.results) * 0.2:
            suggestions.append("Many receipts have zero amounts. Consider adding more amount patterns.")
        
        # OCR error suggestions
        if patterns['common_ocr_errors']:
            suggestions.append("Common OCR errors detected:")
            for error_type, files in patterns['common_ocr_errors'].items():
                if files:
                    suggestions.append(f"  - {error_type}: {len(files)} occurrences")
        
        # Currency suggestions
        currencies = amount_analysis.get('currency_distribution', {})
        if 'UNKNOWN' in currencies and currencies['UNKNOWN'] > len(self.results) * 0.1:
            suggestions.append("Many receipts have unknown currency. Add currency patterns for your region.")
        
        return suggestions
    
    def generate_report(self) -> str:
        """Generate a comprehensive analysis report."""
        report = []
        report.append("="*60)
        report.append("RECEIPT EXTRACTION ANALYSIS REPORT")
        report.append("="*60)
        report.append(f"\nTotal receipts analyzed: {len(self.results)}")
        report.append(f"Processing date: {self.data.get('processing_date', 'Unknown')}")
        
        # Merchant confidence analysis
        report.append("\n" + "-"*40)
        report.append("MERCHANT EXTRACTION ANALYSIS")
        report.append("-"*40)
        
        confidence = self.analyze_merchant_confidence()
        if confidence:
            report.append(f"Average confidence: {confidence['average']:.2%}")
            report.append(f"Range: {confidence['min']:.2%} - {confidence['max']:.2%}")
            report.append("\nConfidence distribution:")
            for range_name, count in confidence['distribution'].items():
                report.append(f"  {range_name}: {count} receipts")
        
        # Amount analysis
        report.append("\n" + "-"*40)
        report.append("AMOUNT EXTRACTION ANALYSIS")
        report.append("-"*40)
        
        amounts = self.analyze_amounts()
        if amounts:
            report.append(f"Total amount: {amounts['total']:.2f}")
            report.append(f"Average amount: {amounts['average']:.2f}")
            report.append(f"Range: {amounts['min']:.2f} - {amounts['max']:.2f}")
            report.append(f"Failed extractions (zero amount): {amounts['zero_amounts']}")
            
            report.append("\nCurrency distribution:")
            for currency, count in amounts['currency_distribution'].items():
                report.append(f"  {currency}: {count} receipts")
            
            report.append("\nAmount ranges:")
            for range_name, count in amounts['amount_ranges'].items():
                report.append(f"  {range_name}: {count} receipts")
        
        # Failed extractions
        patterns = self.find_extraction_patterns()
        
        if patterns['failed_merchants']:
            report.append("\n" + "-"*40)
            report.append("LOW CONFIDENCE MERCHANT EXTRACTIONS")
            report.append("-"*40)
            for fail in patterns['failed_merchants'][:5]:  # Show first 5
                report.append(f"\nFile: {fail['file']}")
                report.append(f"Extracted: '{fail['extracted']}' (confidence: {fail['confidence']:.2%})")
                report.append(f"Preview: {fail['preview']}...")
        
        # Suggestions
        report.append("\n" + "-"*40)
        report.append("IMPROVEMENT SUGGESTIONS")
        report.append("-"*40)
        
        suggestions = self.suggest_improvements()
        for i, suggestion in enumerate(suggestions, 1):
            report.append(f"{i}. {suggestion}")
        
        return "\n".join(report)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze receipt extraction results"
    )
    
    parser.add_argument("results_file", help="JSON file with extraction results")
    parser.add_argument("-o", "--output", help="Save analysis report to file")
    parser.add_argument("--export-failed", help="Export failed extractions to JSON")
    
    args = parser.parse_args()
    
    # Check if file exists
    if not Path(args.results_file).exists():
        print(f"Error: {args.results_file} not found")
        return
    
    # Analyze results
    analyzer = ExtractionAnalyzer(args.results_file)
    report = analyzer.generate_report()
    
    # Display report
    print(report)
    
    # Save report if requested
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\nReport saved to: {args.output}")
    
    # Export failed extractions if requested
    if args.export_failed:
        patterns = analyzer.find_extraction_patterns()
        export_data = {
            'failed_merchants': patterns['failed_merchants'],
            'failed_amounts': patterns['failed_amounts'],
            'common_ocr_errors': dict(patterns['common_ocr_errors'])
        }
        
        with open(args.export_failed, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        print(f"Failed extractions exported to: {args.export_failed}")


if __name__ == "__main__":
    main()