"""
UI Structure Analyzer for Image PII Redaction
Identifies UI elements (buttons, labels, menus) from OCR coordinates to apply FORCED guardrails
"""

import re
from typing import List, Tuple, Dict, Set
from dataclasses import dataclass
from .image_processor import TextRegion


@dataclass
class UIElement:
    """Represents a detected UI element"""
    region_id: int
    text: str
    element_type: str  # 'button', 'label', 'menu', 'header', 'navigation'
    coordinates: Tuple[int, int, int, int]
    confidence: float
    forced_policy: str  # POP1 for UI elements


class UIStructureAnalyzer:
    """
    Analyzes OCR text regions to identify UI structural elements
    Applies FORCED guardrails to preserve UI functionality
    """
    
    def __init__(self):
        """Initialize with UI-specific structural patterns"""
        self.ui_structural_patterns = self._load_ui_patterns()
        self.ui_element_indicators = self._load_ui_indicators()
        
    def _load_ui_patterns(self) -> List[Tuple[str, str]]:
        """
        Universal UI patterns that should be FORCED to POP1 (preserve)
        Focus on obvious, cross-application UI elements
        """
        return [
            # Common button text (universal across apps)
            (r'^(Submit|Cancel|OK|Save|Delete|Edit|Add|Remove|Close)$', 'button'),
            (r'^(Yes|No|Apply|Reset|Clear|Refresh|Reload)$', 'button'),
            (r'^(Login|Sign In|Log In|Log Out|Sign Up|Register)$', 'button'),
            (r'^(Search|Filter|Sort|Export|Download|Upload|Print)$', 'button'),
            
            # Navigation (universal)
            (r'^(Home|Back|Next|Previous|Menu|More|Options)$', 'navigation'),
            (r'^(Settings|Profile|Account|Help|About|Contact)$', 'navigation'),
            
            # Form field labels (ending with colon = definitely UI)
            (r'^.+:$', 'label'),  # Anything ending with colon is a label
            
            # Common menu items
            (r'^(File|Edit|View|Tools|Window|Help)$', 'menu'),
            (r'^(Copy|Paste|Cut|Undo|Redo|Select All)$', 'menu'),
            
            # Status/state indicators (short, generic terms)
            (r'^(Active|Inactive|Enabled|Disabled|On|Off)$', 'status'),
            (r'^(Success|Error|Warning|Info|Loading)$', 'status'),
            
            # Page/section titles (ending with common suffixes)
            (r'^.*(Dashboard|Settings|Profile|Admin|Manager)$', 'page_title'),
            
            # Table headers (single words, common business terms)
            (r'^(Name|Email|Phone|Date|Status|Type|Category|ID)$', 'table_header'),
            (r'^(Created|Modified|Updated|Active|Total|Count)$', 'table_header'),
        ]
    
    def _load_ui_indicators(self) -> Dict[str, List[str]]:
        """
        Additional indicators for UI element detection based on visual context
        """
        return {
            'button_indicators': [
                'click', 'press', 'tap', 'select', 'choose', 'submit', 'cancel',
                'ok', 'yes', 'no', 'confirm', 'save', 'delete', 'edit', 'add'
            ],
            'label_indicators': [
                ':', 'enter', 'input', 'type', 'select', 'choose'
            ],
            'navigation_indicators': [
                'home', 'back', 'next', 'previous', 'menu', 'tab', 'page'
            ],
            'common_ui_terms': [
                'login', 'logout', 'signin', 'signup', 'register', 'account',
                'profile', 'settings', 'preferences', 'dashboard', 'admin'
            ]
        }
    
    def analyze_ui_structure(self, text_regions: List[TextRegion], 
                           image_dimensions: Tuple[int, int]) -> Dict:
        """
        Analyze text regions to identify UI structural elements
        
        Args:
            text_regions: List of OCR detected text regions
            image_dimensions: (width, height) of the image
            
        Returns:
            Dict with UI structure analysis and forced decisions
        """
        ui_elements = []
        forced_decisions = {}
        ambiguous_regions = []
        
        for i, region in enumerate(text_regions):
            analysis = self._analyze_single_region(region, i, text_regions, image_dimensions)
            
            if analysis['is_ui_element']:
                # FORCED decision - preserve UI elements
                ui_elements.append(UIElement(
                    region_id=i,
                    text=region.text,
                    element_type=analysis['element_type'],
                    coordinates=region.bbox,
                    confidence=analysis['confidence'],
                    forced_policy='POP1'
                ))
                
                forced_decisions[i] = {
                    'policy': 'POP1',
                    'reason': f"FORCED: UI {analysis['element_type']} - preserve functionality",
                    'method': 'ui_structural_guardrail',
                    'confidence': analysis['confidence']
                }
            else:
                # Send to AI for contextual analysis
                ambiguous_regions.append(i)
        
        return {
            'ui_elements': ui_elements,
            'forced_decisions': forced_decisions,
            'ambiguous_regions': ambiguous_regions,
            'ui_structure_summary': self._create_ui_summary(ui_elements),
            'coverage_stats': {
                'total_regions': len(text_regions),
                'ui_elements_found': len(ui_elements),
                'forced_to_pop1': len(forced_decisions),
                'sent_to_ai': len(ambiguous_regions),
                'forced_coverage': len(ui_elements) / len(text_regions) if text_regions else 0
            }
        }
    
    def _analyze_single_region(self, region: TextRegion, region_id: int, 
                             all_regions: List[TextRegion], 
                             image_dimensions: Tuple[int, int]) -> Dict:
        """Analyze a single text region for UI element characteristics"""
        
        text = region.text.strip()
        
        # Check against structural patterns first
        for pattern, element_type in self.ui_structural_patterns:
            if re.match(pattern, text, re.IGNORECASE):
                return {
                    'is_ui_element': True,
                    'element_type': element_type,
                    'confidence': 0.95,
                    'detection_method': 'pattern_match',
                    'pattern': pattern
                }
        
        # Coordinate-based analysis
        coord_analysis = self._analyze_coordinates(region, all_regions, image_dimensions)
        
        # Text content analysis
        content_analysis = self._analyze_text_content(text)
        
        # Combine analyses
        combined_confidence = (coord_analysis['confidence'] + content_analysis['confidence']) / 2
        
        if combined_confidence > 0.7:
            element_type = coord_analysis.get('suggested_type', content_analysis.get('suggested_type', 'generic_ui'))
            return {
                'is_ui_element': True,
                'element_type': element_type,
                'confidence': combined_confidence,
                'detection_method': 'coordinate_and_content',
                'coordinate_analysis': coord_analysis,
                'content_analysis': content_analysis
            }
        
        return {
            'is_ui_element': False,
            'confidence': combined_confidence,
            'likely_data': True
        }
    
    def _analyze_coordinates(self, region: TextRegion, all_regions: List[TextRegion], 
                           image_dimensions: Tuple[int, int]) -> Dict:
        """Analyze region coordinates for UI element characteristics"""
        
        x1, y1, x2, y2 = region.bbox
        width = x2 - x1
        height = y2 - y1
        img_width, img_height = image_dimensions
        
        # Relative position analysis
        rel_x = x1 / img_width
        rel_y = y1 / img_height
        rel_width = width / img_width
        rel_height = height / img_height
        
        confidence = 0.0
        suggested_type = 'unknown'
        indicators = []
        
        # Button-like characteristics (small, often positioned at edges/corners)
        if height < 40 and width < 200:
            if rel_x < 0.1 or rel_x > 0.8 or rel_y < 0.1 or rel_y > 0.8:
                confidence += 0.3
                suggested_type = 'button'
                indicators.append('edge_positioned_small_rect')
        
        # Label-like characteristics (left-aligned, small height)
        if rel_x < 0.3 and height < 30:
            confidence += 0.4
            suggested_type = 'label'
            indicators.append('left_aligned_small_height')
        
        # Header-like characteristics (top portion, wider)
        if rel_y < 0.2 and rel_width > 0.1:
            confidence += 0.3
            suggested_type = 'header'
            indicators.append('top_positioned_wide')
        
        # Navigation-like characteristics (consistent spacing with other elements)
        nav_confidence = self._check_navigation_alignment(region, all_regions)
        if nav_confidence > 0.5:
            confidence += nav_confidence * 0.4
            suggested_type = 'navigation'
            indicators.append('aligned_with_others')
        
        return {
            'confidence': min(confidence, 1.0),
            'suggested_type': suggested_type,
            'indicators': indicators,
            'relative_position': {'x': rel_x, 'y': rel_y, 'width': rel_width, 'height': rel_height}
        }
    
    def _analyze_text_content(self, text: str) -> Dict:
        """Analyze text content for UI element indicators"""
        
        text_lower = text.lower()
        confidence = 0.0
        suggested_type = 'unknown'
        indicators = []
        
        # Check against UI indicators
        for category, terms in self.ui_element_indicators.items():
            matches = sum(1 for term in terms if term in text_lower)
            if matches > 0:
                confidence += matches * 0.2
                if 'button' in category:
                    suggested_type = 'button'
                elif 'label' in category:
                    suggested_type = 'label'
                elif 'navigation' in category:
                    suggested_type = 'navigation'
                indicators.append(f'{category}_match')
        
        # Short text often indicates UI elements
        if len(text) < 20:
            confidence += 0.2
            indicators.append('short_text')
        
        # Common UI patterns
        if text.endswith(':'):
            confidence += 0.4
            suggested_type = 'label'
            indicators.append('ends_with_colon')
        
        if text.isupper() and len(text) < 15:
            confidence += 0.3
            suggested_type = 'button'
            indicators.append('all_caps_short')
        
        return {
            'confidence': min(confidence, 1.0),
            'suggested_type': suggested_type,
            'indicators': indicators
        }
    
    def _check_navigation_alignment(self, region: TextRegion, all_regions: List[TextRegion]) -> float:
        """Check if region is aligned with other regions (indicating navigation/menu)"""
        
        x1, y1, x2, y2 = region.bbox
        
        # Look for other regions at similar Y position (horizontal nav)
        horizontal_aligned = 0
        for other in all_regions:
            if other == region:
                continue
            ox1, oy1, ox2, oy2 = other.bbox
            if abs(y1 - oy1) < 10:  # Similar Y position
                horizontal_aligned += 1
        
        # Look for other regions at similar X position (vertical nav)
        vertical_aligned = 0
        for other in all_regions:
            if other == region:
                continue
            ox1, oy1, ox2, oy2 = other.bbox
            if abs(x1 - ox1) < 10:  # Similar X position
                vertical_aligned += 1
        
        # Return confidence based on alignment
        max_aligned = max(horizontal_aligned, vertical_aligned)
        return min(max_aligned * 0.2, 1.0)
    
    def _create_ui_summary(self, ui_elements: List[UIElement]) -> Dict:
        """Create summary of detected UI structure"""
        
        element_counts = {}
        for element in ui_elements:
            element_counts[element.element_type] = element_counts.get(element.element_type, 0) + 1
        
        return {
            'total_ui_elements': len(ui_elements),
            'element_types': element_counts,
            'ui_coverage': f"{len(ui_elements)} UI elements will be preserved",
            'structure_confidence': sum(e.confidence for e in ui_elements) / len(ui_elements) if ui_elements else 0
        }


def apply_ui_forced_guardrails(text_regions: List[TextRegion], 
                              image_dimensions: Tuple[int, int]) -> Dict:
    """
    Main function to apply UI FORCED guardrails
    
    Returns:
        Dict with forced decisions and regions to send to AI
    """
    analyzer = UIStructureAnalyzer()
    return analyzer.analyze_ui_structure(text_regions, image_dimensions)
