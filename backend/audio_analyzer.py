import numpy as np
import base64
import struct
from advanced_audio_analyzer import MLChildResponseMonitor  # Updated import

# Singleton instance of the new ML-powered monitor
# This replaces the old AudioAnalyzer with the new ML-based system
audio_analyzer = MLChildResponseMonitor()

# The ML system provides enhanced analysis of natural vocal responses
# Key differences from the old system:
# - No name call detection (focuses on natural vocalizations)
# - ML-powered autism risk assessment
# - Comprehensive vocal feature analysis
# - Clinical interpretations and recommendations

# For backward compatibility, we can create a wrapper if needed
# The new process_vocal_response method returns a much richer structure

def process_chunk_compatible(audio_base64):
    """
    Compatibility wrapper that maintains the old interface if needed
    Converts the new ML analysis to a structure similar to the old one
    """
    # Use the new ML system
    ml_result = audio_analyzer.process_vocal_response(audio_base64)
    
    # Map to a structure similar to the old ChildResponseMonitor
    compatible_result = {
        # Basic response detection (similar to old system)
        'response_detected': ml_result['response_detected'],
        'response_strength': ml_result['response_strength'],
        
        # Convert ML analysis to scores similar to old system
        'response_quality_score': ml_result['autism_risk_assessment']['vocal_quality_score'],
        'autistic_pattern_score': ml_result['autism_risk_assessment']['overall_likelihood'],
        
        # Enhanced ML features
        'ml_analysis': {
            'risk_level': ml_result['autism_risk_assessment']['risk_level'],
            'confidence': ml_result['autism_risk_assessment']['confidence'],
            'atypical_patterns': ml_result['atypical_patterns'],
            'feature_analysis': ml_result['feature_analysis'],
            'clinical_interpretation': ml_result['clinical_interpretation'],
            'recommendations': ml_result['recommendations']
        },
        
        # Backward compatibility flags
        'flags': {
            'high_risk': ml_result['autism_risk_assessment']['risk_level'] == 'high',
            'moderate_risk': ml_result['autism_risk_assessment']['risk_level'] == 'moderate',
            'atypical_vocal_patterns': len(ml_result['atypical_patterns']) > 0
        }
    }
    
    return compatible_result

# Main export - you can use either:
# 1. The new ML system directly: audio_analyzer.process_vocal_response(audio_base64)
# 2. The compatibility wrapper: process_chunk_compatible(audio_base64)

# Example usage:
"""
# Direct ML analysis (recommended):
result = audio_analyzer.process_vocal_response(audio_base64)
print(f"Autism likelihood: {result['autism_risk_assessment']['overall_likelihood']}")
print(f"Risk level: {result['autism_risk_assessment']['risk_level']}")

# Or using compatibility wrapper:
compatible_result = process_chunk_compatible(audio_base64)
print(f"Quality score: {compatible_result['response_quality_score']}")
print(f"Pattern score: {compatible_result['autistic_pattern_score']}")
"""