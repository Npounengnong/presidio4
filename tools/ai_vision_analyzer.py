"""
AI Vision Analysis Module for Image PII Redaction
Provides contextual understanding of UI elements and sensitive data
"""

import os
import base64
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import json
import time

# AI API clients
import openai
from anthropic import Anthropic
import google.generativeai as genai
from groq import Groq

from .image_processor import TextRegion, ImageAnalysisResult


@dataclass
class ContextDecision:
    """AI decision about text region context and policy assignment"""
    region_id: int
    text: str
    policy: str  # "POP1", "POP2", "POP3"
    confidence: float
    reasoning: str
    upgrade_downgrade: str = "none"


@dataclass
class VisionAnalysisResult:
    """Results from AI vision analysis"""
    decisions: List[ContextDecision]
    ui_understanding: Dict[str, Any]
    processing_time: float
    api_used: str


class AIVisionAnalyzer:
    """
    Uses AI vision models to understand image context and make redaction decisions
    Supports multiple AI providers for redundancy and comparison
    """
    
    def __init__(self):
        """Initialize AI clients from environment variables"""
        self.openai_client = None
        self.anthropic_client = None
        self.gemini_model = None
        self.groq_client = None
        
        self._setup_ai_clients()
    
    def _setup_ai_clients(self):
        """Setup available AI clients based on environment variables"""
        print("🤖 Setting up AI vision clients...")
        
        # OpenAI GPT-4V
        if os.getenv('OPENAI_API_KEY'):
            self.openai_client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
            print("   ✅ OpenAI GPT-4V ready")
        
        # Anthropic Claude Vision
        if os.getenv('ANTHROPIC_API_KEY'):
            self.anthropic_client = Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
            print("   ✅ Anthropic Claude Vision ready")
        
        # Google Gemini Vision
        if os.getenv('GEMINI_API_KEY'):
            genai.configure(api_key=os.getenv('GEMINI_API_KEY'))
            self.gemini_model = genai.GenerativeModel('gemini-pro-vision')
            print("   ✅ Google Gemini Vision ready")
        
        # Groq Vision (if available)
        if os.getenv('GROQ_API_KEY'):
            self.groq_client = Groq(api_key=os.getenv('GROQ_API_KEY'))
            print("   ✅ Groq Vision ready")
        
        if not any([self.openai_client, self.anthropic_client, self.gemini_model, self.groq_client]):
            print("   ⚠️  No AI vision clients available - check environment variables")
    
    def analyze_image_context(self, image_path: str, ocr_result: ImageAnalysisResult, 
                            preferred_provider: str = "openai", focus_regions: List[int] = None) -> VisionAnalysisResult:
        """
        Analyze image with AI vision to understand context and make redaction decisions
        """
        start_time = time.time()
        
        # Filter to focus regions if specified
        if focus_regions is not None:
            regions_to_analyze = [ocr_result.text_regions[i] for i in focus_regions]
            print(f"🧠 Analyzing image context with AI vision...")
            print(f"   📊 {len(regions_to_analyze)} ambiguous regions sent to AI (filtered from {len(ocr_result.text_regions)} total)")
        else:
            regions_to_analyze = ocr_result.text_regions
            print(f"🧠 Analyzing image context with AI vision...")
            print(f"   📊 {len(regions_to_analyze)} text regions to analyze")
        
        # Create context prompt
        prompt = self._create_analysis_prompt(regions_to_analyze)
        
        # Use Groq Llama 4 Scout for vision analysis (GPT-OSS is text-only)
        if preferred_provider == "groq" and self.groq_client:
            result = self._analyze_with_groq_vision(image_path, prompt)
            api_used = "Groq Llama 4 Scout"
        elif preferred_provider == "openai" and self.openai_client:
            result = self._analyze_with_openai(image_path, prompt)
            api_used = "OpenAI GPT-4V"
        elif preferred_provider == "anthropic" and self.anthropic_client:
            result = self._analyze_with_anthropic(image_path, prompt)
            api_used = "Anthropic Claude"
        elif preferred_provider == "gemini" and self.gemini_model:
            result = self._analyze_with_gemini(image_path, prompt)
            api_used = "Google Gemini"
        else:
            # Fallback to any available provider
            result = self._analyze_with_fallback(image_path, prompt)
            api_used = "Fallback Provider"
        
        processing_time = time.time() - start_time
        
        vision_result = VisionAnalysisResult(
            decisions=result.get('decisions', []),
            ui_understanding=result.get('ui_understanding', {}),
            processing_time=processing_time,
            api_used=api_used
        )
        
        print(f"   ⚡ AI analysis completed in {processing_time:.2f}s")
        print(f"   🎯 {len(vision_result.decisions)} redaction decisions made")
        
        return vision_result
    
    def _create_analysis_prompt(self, text_regions: List[TextRegion]) -> str:
        """Create structured prompt for AI vision analysis with policy system"""
        
        # Convert text regions to prompt format
        regions_data = []
        for i, region in enumerate(text_regions):
            regions_data.append({
                "id": i,
                "text": region.text,
                "coordinates": region.bbox,
                "initial_classification": region.context_type
            })
        
        prompt = f"""
UI STRUCTURE ANALYSIS - Aggressive Data Redaction for Dashboard Templates

MISSION: Create a "UI skeleton" template by preserving ONLY the interface structure and REDACTING ALL DATA VALUES.

GOAL: Downstream AI agents should see the UI layout and functionality WITHOUT seeing any actual data.

REFINED POLICY SYSTEM:
- POP1 (PRESERVE): UI structure, navigation, labels, column headers - the "skeleton" of the application
- POP2 (REDACT): ALL data values - numbers, names, any content that varies between users/sessions

AMBIGUOUS REGIONS TO ANALYZE: {json.dumps(regions_data, indent=2)}

✅ PRESERVE (→ POP1) - UI SKELETON ONLY:
- Navigation menus: "Reports", "Configuration", "File Audit", "Risk Analysis"
- Tab names: "Overview", "Reports", "Alert", "Storage"
- Column headers: "OWNER NAME", "FILE COUNT", "FOLDER COUNT"
- Section titles: "Files Owned by Stale Users", "Ownership Summary"
- UI labels: "Disabled", "Active", "Enabled" (when part of UI, not data)
- Small connectors: "by", "with", "on", "and"

❌ REDACT (→ POP2) - ALL DATA VALUES:
- **ALL NUMBERS (NO EXCEPTIONS)**: 7029, 161, 4294, 1443, 19806, 43527, 26383, 154049 → POP2
  - Includes dashboard metrics, KPIs, counts - EVERYTHING numeric is data
  - EXCEPTION ONLY: Percentages like "15%", "47%" are UI metrics → POP1
- **ALL names**: Marvin, Megan, Harry, Shirley, Aarvin → POP2
- **ALL table cell data**: Any value that appears in a data cell → POP2
- **User-specific values**: Anything that changes between users/sessions → POP2
- **System account names in data context**: Even "Local System" if it's data → POP2
- **Alphanumeric with 3+ digits**: abc123, user456, etc. → POP2

CRITICAL DECISION RULE:
Ask: "Would this be the SAME for all users viewing this screen type, or does it contain ACTUAL DATA?"
- Same for all users (UI structure) → POP1
- Different per user/session (data values) → POP2

EXAMPLES:
- "OWNER NAME" (column header) → POP1 ✅
- "Marvin" (value in that column) → POP2 ❌
- "FILE COUNT" (column header) → POP1 ✅  
- "7029" (count value) → POP2 ❌
- "19806" (big dashboard metric) → POP2 ❌ (still data!)
- "Files Owned by Stale Users" (section title) → POP1 ✅
- "15%" (UI metric percentage) → POP1 ✅ (exception)
- Any pure number → POP2 ❌
- Any text with 3+ digits → POP2 ❌

🚨 CRITICAL: ALL NUMBERS ARE DATA - Even if they look like UI metrics, they represent actual values that change!

BE AGGRESSIVE: When in doubt, REDACT (POP2). We want a clean UI template, not the actual data.

PATTERN LEARNING: For ambiguous regions you classify as PII, suggest regex patterns that could catch similar cases in the future.

Return JSON format:
{{
  "decisions": [
    {{
      "region_id": 0,
      "text": "example text",
      "policy": "POP1",
      "confidence": 0.95,
      "reasoning": "This is a form label needed for UI context",
      "upgrade_downgrade": "none/upgrade/downgrade from initial classification"
    }}
  ],
  "suggested_patterns": [
    {{
      "pattern": "^[A-Z][a-z]{{4,}}$",
      "category": "personal_name",
      "description": "Capitalized personal names in owner columns",
      "examples": ["Marvin", "Megan", "Henry"],
      "confidence": 0.9,
      "policy": "POP2",
      "context": "Appears in data tables as owner/user names"
    }}
  ]
}}
"""
        return prompt
    
    def _analyze_with_openai(self, image_path: str, prompt: str) -> Dict:
        """Analyze using OpenAI GPT-4V"""
        try:
            # Encode image to base64
            with open(image_path, "rb") as image_file:
                encoded_image = base64.b64encode(image_file.read()).decode('utf-8')
            
            response = self.openai_client.chat.completions.create(
                model="gpt-4-vision-preview",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{encoded_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=2000
            )
            
            # Parse JSON response
            response_text = response.choices[0].message.content
            return json.loads(response_text)
            
        except Exception as e:
            print(f"❌ OpenAI analysis failed: {e}")
            return {"decisions": [], "ui_understanding": {}}
    
    def _analyze_with_anthropic(self, image_path: str, prompt: str) -> Dict:
        """Analyze using Anthropic Claude Vision"""
        try:
            # Read image as base64
            with open(image_path, "rb") as image_file:
                encoded_image = base64.b64encode(image_file.read()).decode('utf-8')
            
            response = self.anthropic_client.messages.create(
                model="claude-3-sonnet-20240229",
                max_tokens=2000,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": encoded_image
                                }
                            },
                            {"type": "text", "text": prompt}
                        ]
                    }
                ]
            )
            
            # Parse JSON response
            response_text = response.content[0].text
            return json.loads(response_text)
            
        except Exception as e:
            print(f"❌ Anthropic analysis failed: {e}")
            return {"decisions": [], "ui_understanding": {}}
    
    def _analyze_with_groq_vision(self, image_path: str, prompt: str) -> Dict:
        """Analyze using Groq Llama 4 Scout (vision model) with robust error handling"""
        try:
            # Encode image to base64
            with open(image_path, "rb") as image_file:
                encoded_image = base64.b64encode(image_file.read()).decode('utf-8')
            
            response = self.groq_client.chat.completions.create(
                model="meta-llama/llama-4-scout-17b-16e-instruct",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{encoded_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=2000,
                temperature=0.1
            )
            
            # Get response text
            response_text = response.choices[0].message.content
            
            if not response_text or not response_text.strip():
                print(f"❌ Groq returned empty response")
                return {"decisions": [], "suggested_patterns": []}
            
            # Try to extract JSON from markdown code blocks if present
            if "```json" in response_text:
                json_start = response_text.find("```json") + 7
                json_end = response_text.find("```", json_start)
                response_text = response_text[json_start:json_end].strip()
            elif "```" in response_text:
                json_start = response_text.find("```") + 3
                json_end = response_text.find("```", json_start)
                response_text = response_text[json_start:json_end].strip()
            
            # Parse JSON with better error handling
            try:
                result = json.loads(response_text)
                return result
            except json.JSONDecodeError as je:
                print(f"❌ Groq JSON parse error: {je}")
                print(f"   Response preview: {response_text[:200]}")
                return {"decisions": [], "suggested_patterns": []}
            
        except Exception as e:
            print(f"❌ Groq Llama 4 Scout analysis failed: {e}")
            return {"decisions": [], "suggested_patterns": []}
    
    def _analyze_with_gemini(self, image_path: str, prompt: str) -> Dict:
        """Analyze using Google Gemini Vision"""
        try:
            from PIL import Image
            
            # Load image for Gemini
            image = Image.open(image_path)
            
            response = self.gemini_model.generate_content([prompt, image])
            
            # Parse JSON response
            return json.loads(response.text)
            
        except Exception as e:
            print(f"❌ Gemini analysis failed: {e}")
            return {"decisions": [], "ui_understanding": {}}
    
    def _analyze_with_fallback(self, image_path: str, prompt: str) -> Dict:
        """Try available providers in order"""
        providers = [
            ("openai", self._analyze_with_openai),
            ("anthropic", self._analyze_with_anthropic),
            ("gemini", self._analyze_with_gemini)
        ]
        
        for provider_name, analyze_func in providers:
            try:
                result = analyze_func(image_path, prompt)
                if result.get("decisions"):
                    print(f"   ✅ Fallback successful with {provider_name}")
                    return result
            except:
                continue
        
        print("   ❌ All AI providers failed")
        return {"decisions": [], "ui_understanding": {}}
    
    def apply_guardrails(self, vision_result: VisionAnalysisResult, 
                        ocr_result: ImageAnalysisResult) -> VisionAnalysisResult:
        """
        Apply FORCED guardrails to override AI decisions where necessary
        Similar to document pipeline guardrails but for UI elements
        """
        print("🛡️  Applying FORCED guardrails...")
        
        guardrail_patterns = [
            # Always preserve common UI elements
            r'^(login|logout|submit|save|cancel|ok|delete|edit|create|update|back|next|home)$',
            # Always preserve form labels ending with :
            r'^.+:$',
            # Always preserve navigation elements
            r'^(dashboard|settings|profile|menu|nav|home|help|about)$',
            # Always preserve page titles and headers
            r'^(welcome|overview|summary|report|analytics)$'
        ]
        
        forced_count = 0
        
        for decision in vision_result.decisions:
            # Check if this text matches guardrail patterns
            text_lower = decision.text.lower().strip()
            
            for pattern in guardrail_patterns:
                import re
                if re.match(pattern, text_lower, re.IGNORECASE):
                    if decision.should_redact:
                        decision.should_redact = False
                        decision.reasoning = f"FORCED GUARDRAIL: {decision.reasoning}"
                        decision.context_type = "ui_element"
                        forced_count += 1
                    break
        
        if forced_count > 0:
            print(f"   🔧 FORCED {forced_count} UI elements to preserve")
        
        return vision_result


if __name__ == "__main__":
    # Test the AI vision analyzer
    from image_processor import ImageProcessor
    
    processor = ImageProcessor()
    analyzer = AIVisionAnalyzer()
    
    # Test with passport image
    test_image = "data/passport.jpg"
    ocr_result = processor.process_image(test_image)
    vision_result = analyzer.analyze_image_context(test_image, ocr_result)
    
    print(f"\n🧠 AI Vision Analysis Results:")
    print(f"   🔍 {len(vision_result.decisions)} decisions made")
    
    for decision in vision_result.decisions:
        action = "REDACT" if decision.should_redact else "PRESERVE"
        print(f"   {action}: '{decision.text}' ({decision.context_type}) - {decision.reasoning[:50]}...")
