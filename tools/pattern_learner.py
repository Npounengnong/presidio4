"""
Pattern Learning Module - AI-Suggested Pattern Collection and Export
Enables the system to learn from AI decisions and improve over time
"""

import json
import re
from pathlib import Path
from typing import List, Dict
from datetime import datetime


class PatternLearner:
    """
    Collects AI-suggested patterns and exports them for review/integration
    Enables self-improving PII detection
    """
    
    def __init__(self, storage_path: str = "learned_patterns.json"):
        self.storage_path = Path(storage_path)
        self.patterns = self._load_patterns()
    
    def _load_patterns(self) -> List[Dict]:
        """Load existing learned patterns"""
        if self.storage_path.exists():
            with open(self.storage_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []
    
    def add_suggested_patterns(self, patterns: List[Dict], source_image: str):
        """
        Add AI-suggested patterns from an analysis session
        
        Args:
            patterns: List of pattern suggestions from AI
            source_image: Path to the image that generated these suggestions
        """
        timestamp = datetime.now().isoformat()
        
        for pattern in patterns:
            # Add metadata
            pattern_entry = {
                **pattern,
                'suggested_at': timestamp,
                'source_image': source_image,
                'status': 'pending_review',  # pending_review, approved, rejected
                'times_suggested': 1
            }
            
            # Check if similar pattern already exists
            existing = self._find_similar_pattern(pattern['pattern'])
            if existing:
                # Increment suggestion count
                existing['times_suggested'] += 1
                existing['last_suggested'] = timestamp
                existing['examples'].extend(pattern.get('examples', []))
                # Keep unique examples
                existing['examples'] = list(set(existing['examples']))
            else:
                self.patterns.append(pattern_entry)
        
        self._save_patterns()
    
    def _find_similar_pattern(self, pattern: str) -> Dict:
        """Find if a similar pattern already exists"""
        for p in self.patterns:
            if p['pattern'] == pattern:
                return p
        return None
    
    def export_to_yaml(self, output_path: str, min_confidence: float = 0.8, 
                      min_suggestions: int = 2, status_filter: str = None):
        """
        Export learned patterns to YAML format for integration
        
        Args:
            output_path: Where to save the YAML file
            min_confidence: Minimum confidence threshold
            min_suggestions: Minimum times pattern was suggested
            status_filter: Filter by status (approved, pending_review, etc.)
        """
        filtered_patterns = []
        
        for p in self.patterns:
            if p['confidence'] >= min_confidence:
                if p['times_suggested'] >= min_suggestions:
                    if status_filter is None or p['status'] == status_filter:
                        filtered_patterns.append(p)
        
        # Group by category
        categorized = {}
        for p in filtered_patterns:
            category = p.get('category', 'uncategorized')
            if category not in categorized:
                categorized[category] = []
            categorized[category].append(p)
        
        # Generate YAML content
        yaml_content = f"""# AI-Learned PII Patterns
# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
# Total patterns: {len(filtered_patterns)}
# Filters applied: confidence>={min_confidence}, suggestions>={min_suggestions}

"""
        
        for category, patterns in categorized.items():
            yaml_content += f"\n# Category: {category}\n"
            yaml_content += f"# Patterns: {len(patterns)}\n"
            
            for p in patterns:
                yaml_content += f"\n# {p['description']}\n"
                yaml_content += f"# Examples: {', '.join(p.get('examples', [])[:3])}\n"
                yaml_content += f"# Confidence: {p['confidence']}, Suggested: {p['times_suggested']} times\n"
                yaml_content += f"# Policy: {p['policy']}\n"
                yaml_content += f"- pattern: {p['pattern']}\n"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content)
        
        print(f"✅ Exported {len(filtered_patterns)} patterns to {output_path}")
        return len(filtered_patterns)
    
    def get_statistics(self) -> Dict:
        """Get statistics about learned patterns"""
        stats = {
            'total_patterns': len(self.patterns),
            'by_category': {},
            'by_status': {},
            'high_confidence': 0,
            'frequently_suggested': 0
        }
        
        for p in self.patterns:
            # Category stats
            category = p.get('category', 'uncategorized')
            stats['by_category'][category] = stats['by_category'].get(category, 0) + 1
            
            # Status stats
            status = p.get('status', 'unknown')
            stats['by_status'][status] = stats['by_status'].get(status, 0) + 1
            
            # Quality metrics
            if p['confidence'] >= 0.8:
                stats['high_confidence'] += 1
            if p['times_suggested'] >= 3:
                stats['frequently_suggested'] += 1
        
        return stats
    
    def _save_patterns(self):
        """Save patterns to storage"""
        with open(self.storage_path, 'w', encoding='utf-8') as f:
            json.dump(self.patterns, f, indent=2, ensure_ascii=False)
    
    def approve_pattern(self, pattern: str):
        """Mark a pattern as approved for integration"""
        for p in self.patterns:
            if p['pattern'] == pattern:
                p['status'] = 'approved'
                p['approved_at'] = datetime.now().isoformat()
                break
        self._save_patterns()
    
    def reject_pattern(self, pattern: str, reason: str = None):
        """Mark a pattern as rejected"""
        for p in self.patterns:
            if p['pattern'] == pattern:
                p['status'] = 'rejected'
                p['rejected_at'] = datetime.now().isoformat()
                if reason:
                    p['rejection_reason'] = reason
                break
        self._save_patterns()
