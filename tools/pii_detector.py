"""
Core PII Detection Module for Image Redaction Pipeline
Handles pattern loading, text analysis, and PII span detection
"""

import yaml
import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PIISpan:
    """Represents a detected PII span with position and metadata"""
    text: str
    start: int
    end: int
    pattern_id: str
    pattern_type: str
    confidence: float
    coordinates: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2)


@dataclass 
class DetectionResult:
    """Results from PII detection process"""
    original_text: str
    spans: List[PIISpan]
    total_detected: int
    processing_time: float


class PIIDetector:
    """
    Streamlined PII detection for image processing pipeline
    Loads patterns from YAML and performs text-based PII detection
    """
    
    def __init__(self, patterns_file: str = "regex_patterns.yaml"):
        self.patterns = []
        self.pattern_map = {}
        self.load_patterns(patterns_file)
    
    def load_patterns(self, patterns_file: str) -> None:
        """Load PII detection patterns from YAML file"""
        patterns_path = Path(patterns_file)
        
        if not patterns_path.exists():
            raise FileNotFoundError(f"Patterns file not found: {patterns_file}")
        
        try:
            with open(patterns_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
            
            patterns_data = data.get('patterns', {})
            loaded_count = 0
            failed_count = 0
            
            print(f"📚 Loading patterns from {patterns_file}")
            
            for pattern_id, pattern_info in patterns_data.items():
                try:
                    # Compile the regex pattern
                    pattern_regex = pattern_info.get('pattern', '')
                    compiled_pattern = re.compile(pattern_regex, re.IGNORECASE | re.MULTILINE)
                    
                    pattern_entry = {
                        'id': pattern_id,
                        'type': pattern_info.get('type', 'unknown'),
                        'pattern': compiled_pattern,
                        'confidence': pattern_info.get('confidence', 0.5),
                        'validation_info': pattern_info.get('validation_info', '')
                    }
                    
                    self.patterns.append(pattern_entry)
                    self.pattern_map[pattern_id] = pattern_entry
                    loaded_count += 1
                    
                except re.error as e:
                    print(f"⚠️  Skipping {pattern_id}: Invalid regex - {e}")
                    failed_count += 1
                except Exception as e:
                    print(f"⚠️  Skipping {pattern_id}: {e}")
                    failed_count += 1
            
            print(f"✅ Pattern loading complete:")
            print(f"   - Total patterns: {len(patterns_data)}")
            print(f"   - Successfully loaded: {loaded_count}")
            print(f"   - Failed loads: {failed_count}")
            
        except Exception as e:
            raise ValueError(f"Error loading patterns file: {e}")
    
    def detect_pii_in_text(self, text: str) -> List[PIISpan]:
        """
        Detect PII patterns in extracted text
        Returns list of PIISpan objects with position information
        """
        detected_spans = []
        
        if not text or not text.strip():
            return detected_spans
        
        # Run each pattern against the text
        for pattern_entry in self.patterns:
            try:
                matches = pattern_entry['pattern'].finditer(text)
                
                for match in matches:
                    span = PIISpan(
                        text=match.group(),
                        start=match.start(),
                        end=match.end(),
                        pattern_id=pattern_entry['id'],
                        pattern_type=pattern_entry['type'],
                        confidence=pattern_entry['confidence']
                    )
                    detected_spans.append(span)
                    
            except Exception as e:
                print(f"⚠️  Error processing pattern {pattern_entry['id']}: {e}")
                continue
        
        # Sort by start position and remove duplicates
        detected_spans = self._remove_overlapping_spans(detected_spans)
        
        return detected_spans
    
    def _remove_overlapping_spans(self, spans: List[PIISpan]) -> List[PIISpan]:
        """Remove overlapping spans, keeping highest confidence matches"""
        if not spans:
            return spans
        
        # Sort by start position, then by confidence (descending)
        spans.sort(key=lambda x: (x.start, -x.confidence))
        
        filtered_spans = []
        
        for current_span in spans:
            # Check if this span overlaps with any already filtered span
            overlaps = False
            
            for existing_span in filtered_spans:
                if (current_span.start < existing_span.end and 
                    current_span.end > existing_span.start):
                    overlaps = True
                    break
            
            if not overlaps:
                filtered_spans.append(current_span)
        
        return filtered_spans
    
    def get_pattern_stats(self) -> Dict:
        """Get statistics about loaded patterns"""
        type_counts = {}
        for pattern in self.patterns:
            pattern_type = pattern['type']
            type_counts[pattern_type] = type_counts.get(pattern_type, 0) + 1
        
        return {
            'total_patterns': len(self.patterns),
            'pattern_types': type_counts,
            'avg_confidence': sum(p['confidence'] for p in self.patterns) / len(self.patterns) if self.patterns else 0
        }


# Utility functions for common operations
def test_pattern_detection(text_sample: str, patterns_file: str = "regex_patterns.yaml") -> None:
    """Test pattern detection on a sample text"""
    detector = PIIDetector(patterns_file)
    spans = detector.detect_pii_in_text(text_sample)
    
    print(f"\n🧪 Testing PII Detection:")
    print(f"📝 Input text: {text_sample[:100]}...")
    print(f"🔍 Detected {len(spans)} PII spans:")
    
    for i, span in enumerate(spans, 1):
        print(f"   {i}. '{span.text}' ({span.pattern_type}) - confidence: {span.confidence:.2f}")


if __name__ == "__main__":
    # Test the detector
    test_sample = """
    Employee Name: John Smith
    SSN: 123-45-6789
    Email: john@company.com
    Credit Card: 4532 1234 5678 9012
    """
    
    test_pattern_detection(test_sample)
