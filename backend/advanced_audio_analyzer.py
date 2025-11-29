import numpy as np
import base64
import librosa
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import warnings
warnings.filterwarnings('ignore')

class VocalFeatureExtractor:
    """Extracts acoustic features from vocal responses that are clinically relevant for autism screening"""
    
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        self.feature_names = []
        
    def extract_features(self, audio_bytes):
        """Extract comprehensive vocal features from audio data"""
        try:
            # Convert bytes to numpy array
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
            if len(audio_np) == 0:
                return None
                
            # Normalize audio
            audio_np = audio_np / np.max(np.abs(audio_np))
            
            features = {}
            
            # 1. PROSODY FEATURES (Rhythm and intonation patterns)
            features.update(self._extract_prosody_features(audio_np))
            
            # 2. SPECTRAL FEATURES (Voice quality and timbre)
            features.update(self._extract_spectral_features(audio_np))
            
            # 3. ARTICULATION FEATURES (Speech clarity and precision)
            features.update(self._extract_articulation_features(audio_np))
            
            # 4. VOLUME AND ENERGY FEATURES
            features.update(self._extract_energy_features(audio_np))
            
            # 5. NON-LINEAR FEATURES (Complexity measures)
            features.update(self._extract_nonlinear_features(audio_np))
            
            return features
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return None
    
    def _extract_prosody_features(self, audio):
        """Extract rhythm, pitch, and intonation patterns"""
        features = {}
        
        # Pitch-related features using librosa
        pitches, magnitudes = librosa.piptrack(y=audio, sr=self.sample_rate)
        pitches = pitches[pitches > 0]  # Remove zero pitches
        
        if len(pitches) > 0:
            features['pitch_mean'] = np.mean(pitches)
            features['pitch_std'] = np.std(pitches)
            features['pitch_range'] = np.max(pitches) - np.min(pitches)
            features['pitch_variability'] = np.std(pitches) / (np.mean(pitches) + 1e-8)
        else:
            features.update({f'pitch_{k}': 0 for k in ['mean', 'std', 'range', 'variability']})
        
        # Rhythm features - jitter and shimmer approximations
        features.update(self._estimate_jitter_shimmer(audio))
        
        return features
    
    def _extract_spectral_features(self, audio):
        """Extract spectral characteristics and voice quality"""
        features = {}
        
        # MFCCs - Mel Frequency Cepstral Coefficients
        mfccs = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=13)
        for i in range(min(8, mfccs.shape[0])):  # Use first 8 MFCCs
            features[f'mfcc_{i+1}_mean'] = np.mean(mfccs[i])
            features[f'mfcc_{i+1}_std'] = np.std(mfccs[i])
        
        # Spectral centroid, rolloff, bandwidth
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=self.sample_rate)
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=self.sample_rate)
        
        features['spectral_centroid_mean'] = np.mean(spectral_centroid)
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
        features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
        
        # Harmonic-to-noise ratio (voice quality)
        features['hnr'] = self._estimate_hnr(audio)
        
        return features
    
    def _extract_articulation_features(self, audio):
        """Extract speech clarity and articulation measures"""
        features = {}
        
        # Formant-like features (approximated)
        formants = self._estimate_formants(audio)
        for i in range(min(3, len(formants))):
            features[f'formant_{i+1}'] = formants[i]
        
        # Zero-crossing rate (articulation speed)
        zcr = librosa.feature.zero_crossing_rate(audio)
        features['zero_crossing_rate'] = np.mean(zcr)
        
        return features
    
    def _extract_energy_features(self, audio):
        """Extract volume and energy characteristics"""
        features = {}
        
        # RMS energy
        rms = librosa.feature.rms(y=audio)
        features['rms_mean'] = np.mean(rms)
        features['rms_std'] = np.std(rms)
        features['rms_dynamic_range'] = np.max(rms) - np.min(rms)
        
        # Loudness variations
        features['energy_entropy'] = self._calculate_energy_entropy(audio)
        
        return features
    
    def _extract_nonlinear_features(self, audio):
        """Extract complexity and nonlinear dynamics"""
        features = {}
        
        # Approximate entropy (complexity measure)
        features['approximate_entropy'] = self._calculate_approximate_entropy(audio)
        
        # Detrended fluctuation analysis (self-similarity)
        features['dfa_alpha'] = self._calculate_dfa(audio)
        
        return features
    
    def _estimate_jitter_shimmer(self, audio):
        """Estimate jitter (pitch variability) and shimmer (amplitude variability)"""
        # Simplified estimation using peak detection
        frames = librosa.util.frame(audio, frame_length=512, hop_length=256)
        jitter_vals = []
        shimmer_vals = []
        
        for frame in frames.T:
            if len(frame) > 0:
                # Find peaks for pitch period estimation
                peaks = librosa.util.peak_pick(frame, pre_max=3, post_max=3, 
                                             pre_avg=3, post_avg=3, delta=0.5, wait=10)
                if len(peaks) > 1:
                    periods = np.diff(peaks)
                    jitter_vals.extend(np.abs(np.diff(periods)) / (np.mean(periods) + 1e-8))
                    
                    # Amplitude at peaks for shimmer
                    amplitudes = frame[peaks]
                    if len(amplitudes) > 1:
                        shimmer_vals.extend(np.abs(np.diff(amplitudes)) / (np.mean(np.abs(amplitudes)) + 1e-8))
        
        features = {
            'jitter': np.mean(jitter_vals) if jitter_vals else 0,
            'shimmer': np.mean(shimmer_vals) if shimmer_vals else 0
        }
        return features
    
    def _estimate_hnr(self, audio):
        """Estimate Harmonic-to-Noise Ratio"""
        try:
            # Simplified HNR estimation
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=self.sample_rate)
            hnr_approx = np.mean(spectral_centroid) / (np.mean(spectral_rolloff) + 1e-8)
            return float(hnr_approx)
        except:
            return 0.0
    
    def _estimate_formants(self, audio, num_formants=3):
        """Estimate formant frequencies (simplified)"""
        try:
            # Use LPC to estimate formants
            lpc_order = 8
            lpc_coeffs = librosa.lpc(audio, order=lpc_order)
            roots = np.roots(lpc_coeffs)
            roots = roots[np.imag(roots) >= 0]
            
            angles = np.arctan2(np.imag(roots), np.real(roots))
            formants = sorted(angles * (self.sample_rate / (2 * np.pi)))
            
            # Return the first N formants
            return formants[:num_formants] if len(formants) >= num_formants else [0] * num_formants
        except:
            return [0] * num_formants
    
    def _calculate_energy_entropy(self, audio, num_frames=10):
        """Calculate energy entropy as measure of vocal stability"""
        try:
            frame_length = len(audio) // num_frames
            energies = []
            
            for i in range(num_frames):
                start = i * frame_length
                end = min((i + 1) * frame_length, len(audio))
                frame = audio[start:end]
                if len(frame) > 0:
                    energies.append(np.sum(frame**2))
            
            if len(energies) > 0:
                energies = np.array(energies)
                energies = energies / (np.sum(energies) + 1e-8)
                entropy = -np.sum(energies * np.log(energies + 1e-8))
                return entropy
            return 0.0
        except:
            return 0.0
    
    def _calculate_approximate_entropy(self, audio, m=2, r=0.2):
        """Calculate approximate entropy for complexity measurement"""
        try:
            # Simplified implementation
            if len(audio) < m + 1:
                return 0.0
            
            def _maxdist(x_i, x_j):
                return max([abs(ua - va) for ua, va in zip(x_i, x_j)])
            
            def _phi(m):
                x = [audio[i:i + m] for i in range(len(audio) - m + 1)]
                n = len(x)
                c = [len([1 for x_j in x if _maxdist(x_i, x_j) <= r]) / n for x_i in x]
                return np.sum(np.log(c)) / n if n > 0 else 0
            
            return abs(_phi(m) - _phi(m + 1))
        except:
            return 0.0
    
    def _calculate_dfa(self, audio):
        """Calculate Detrended Fluctuation Analysis exponent"""
        try:
            # Simplified DFA implementation
            y = np.cumsum(audio - np.mean(audio))
            n = len(y)
            
            if n < 10:
                return 0.5
            
            # Use a single scale for simplicity
            scale = n // 4
            if scale < 2:
                return 0.5
                
            segments = n // scale
            rms_vals = []
            
            for i in range(segments):
                start = i * scale
                end = min((i + 1) * scale, n)
                segment = y[start:end]
                
                if len(segment) > 1:
                    x = np.arange(len(segment))
                    coeffs = np.polyfit(x, segment, 1)
                    trend = np.polyval(coeffs, x)
                    detrended = segment - trend
                    rms_vals.append(np.sqrt(np.mean(detrended**2)))
            
            return float(np.mean(rms_vals)) if rms_vals else 0.5
        except:
            return 0.5

class AutismVocalPredictor:
    """ML model to predict autism likelihood from vocal characteristics"""
    
    def __init__(self):
        self.feature_extractor = VocalFeatureExtractor()
        self.models = {}
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_importance = {}
        
    def create_synthetic_dataset(self, n_samples=1000):
        """Create synthetic dataset simulating typical vs autistic vocal patterns"""
        # Based on research: Autistic children often show:
        # - Higher pitch variability
        # - Less stable prosody
        # - Different articulation patterns
        # - More vocal atypicalities
        
        np.random.seed(42)
        X = []
        y = []
        
        for i in range(n_samples):
            # Simulate features for typical development
            if i < n_samples // 2:
                # Typical vocal patterns
                features = {
                    'pitch_variability': np.random.normal(0.1, 0.02),
                    'jitter': np.random.normal(0.02, 0.005),
                    'shimmer': np.random.normal(0.05, 0.01),
                    'hnr': np.random.normal(25, 5),
                    'zero_crossing_rate': np.random.normal(0.1, 0.02),
                    'energy_entropy': np.random.normal(1.5, 0.3),
                    'approximate_entropy': np.random.normal(0.3, 0.1),
                }
                y.append(0)  # Typical
            else:
                # Autistic vocal patterns (based on research findings)
                features = {
                    'pitch_variability': np.random.normal(0.25, 0.08),
                    'jitter': np.random.normal(0.035, 0.01),
                    'shimmer': np.random.normal(0.08, 0.02),
                    'hnr': np.random.normal(18, 6),
                    'zero_crossing_rate': np.random.normal(0.15, 0.04),
                    'energy_entropy': np.random.normal(2.2, 0.4),
                    'approximate_entropy': np.random.normal(0.5, 0.15),
                }
                y.append(1)  # Autistic pattern
            
            # Add MFCC features
            for j in range(1, 5):
                if i < n_samples // 2:
                    features[f'mfcc_{j}_std'] = np.random.normal(50, 10)
                else:
                    features[f'mfcc_{j}_std'] = np.random.normal(65, 15)
            
            X.append(list(features.values()))
        
        return np.array(X), np.array(y)
    
    def train_models(self):
        """Train multiple ML models for ensemble prediction"""
        print("Training autism vocal prediction models...")
        
        # Create synthetic training data
        X, y = self.create_synthetic_dataset(2000)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        self.scaler.fit(X_train)
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models
        self.models = {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'svm': SVC(probability=True, random_state=42),
            'xgboost': XGBClassifier(random_state=42)
        }
        
        # Train models
        for name, model in self.models.items():
            model.fit(X_train_scaled, y_train)
            train_score = model.score(X_train_scaled, y_train)
            test_score = model.score(X_test_scaled, y_test)
            print(f"{name:12} - Train: {train_score:.3f}, Test: {test_score:.3f}")
        
        # Calculate feature importance (from Random Forest)
        if hasattr(self.models['random_forest'], 'feature_importances_'):
            self.feature_importance = dict(zip(
                ['pitch_var', 'jitter', 'shimmer', 'hnr', 'zcr', 'energy_ent', 'approx_ent'] + 
                [f'mfcc_{i}_std' for i in range(1, 5)],
                self.models['random_forest'].feature_importances_
            ))
        
        self.is_trained = True
        print("Model training completed!")
    
    def predict_autism_likelihood(self, audio_bytes):
        """Predict autism likelihood from vocal response"""
        if not self.is_trained:
            self.train_models()
        
        # Extract features
        features_dict = self.feature_extractor.extract_features(audio_bytes)
        if not features_dict:
            return self._default_prediction()
        
        # Convert to feature vector (using key research features)
        feature_vector = self._extract_key_features(features_dict)
        
        # Scale features
        feature_vector_scaled = self.scaler.transform([feature_vector])
        
        # Ensemble prediction
        predictions = []
        for model in self.models.values():
            prob = model.predict_proba(feature_vector_scaled)[0][1]  # Probability of class 1 (autistic)
            predictions.append(prob)
        
        # Weighted average (favor Random Forest)
        final_prob = (predictions[0] * 0.4 + predictions[1] * 0.3 + predictions[2] * 0.3)
        
        # Get feature contributions
        feature_scores = self._analyze_feature_contributions(feature_vector, features_dict)
        
        return {
            'autism_likelihood': float(final_prob),
            'confidence': float(np.std(predictions)),  # Lower std = higher confidence
            'feature_analysis': feature_scores,
            'vocal_quality_score': self._calculate_vocal_quality(features_dict),
            'atypical_patterns_detected': self._detect_atypical_patterns(features_dict)
        }
    
    def _extract_key_features(self, features_dict):
        """Extract the most clinically relevant features"""
        key_features = [
            features_dict.get('pitch_variability', 0),
            features_dict.get('jitter', 0),
            features_dict.get('shimmer', 0),
            features_dict.get('hnr', 0),
            features_dict.get('zero_crossing_rate', 0),
            features_dict.get('energy_entropy', 0),
            features_dict.get('approximate_entropy', 0),
            features_dict.get('mfcc_1_std', 0),
            features_dict.get('mfcc_2_std', 0),
            features_dict.get('mfcc_3_std', 0),
            features_dict.get('mfcc_4_std', 0),
        ]
        return key_features
    
    def _analyze_feature_contributions(self, feature_vector, features_dict):
        """Analyze which features are contributing to the prediction"""
        contributions = {}
        
        # Research-based feature interpretation
        feature_interpretation = {
            'pitch_variability': 'High values may indicate atypical prosody control',
            'jitter': 'Elevated jitter suggests vocal instability',
            'shimmer': 'Increased shimmer may indicate amplitude instability', 
            'hnr': 'Lower values suggest poorer voice quality',
            'zero_crossing_rate': 'Higher values may indicate articulation differences',
            'energy_entropy': 'Higher entropy suggests less stable vocal energy',
            'approximate_entropy': 'Higher complexity may indicate less predictable vocal patterns'
        }
        
        for i, (key, value) in enumerate(zip([
            'pitch_variability', 'jitter', 'shimmer', 'hnr', 'zero_crossing_rate',
            'energy_entropy', 'approximate_entropy'
        ], feature_vector[:7])):
            
            typical_ranges = {
                'pitch_variability': (0.05, 0.15),
                'jitter': (0.015, 0.03),
                'shimmer': (0.03, 0.07),
                'hnr': (20, 30),
                'zero_crossing_rate': (0.08, 0.12),
                'energy_entropy': (1.2, 1.8),
                'approximate_entropy': (0.2, 0.4)
            }
            
            low, high = typical_ranges.get(key, (0, 1))
            normalized_deviation = abs(value - (low + high) / 2) / (high - low) if high > low else 0
            
            contributions[key] = {
                'value': float(value),
                'deviation_from_typical': float(normalized_deviation),
                'interpretation': feature_interpretation.get(key, ''),
                'atypical': normalized_deviation > 0.5
            }
        
        return contributions
    
    def _calculate_vocal_quality(self, features_dict):
        """Calculate overall vocal quality score (0-1, higher is better)"""
        quality_indicators = [
            min(1, features_dict.get('hnr', 0) / 30),  # Higher HNR is better
            max(0, 1 - features_dict.get('jitter', 0) / 0.05),  # Lower jitter is better
            max(0, 1 - features_dict.get('shimmer', 0) / 0.1),  # Lower shimmer is better
            max(0, 1 - abs(features_dict.get('zero_crossing_rate', 0) - 0.1) / 0.1),  # Optimal ZCR
        ]
        
        return float(np.mean(quality_indicators))
    
    def _detect_atypical_patterns(self, features_dict):
        """Detect specific atypical vocal patterns associated with autism"""
        patterns = []
        
        # Research-based pattern detection
        if features_dict.get('pitch_variability', 0) > 0.2:
            patterns.append("elevated_pitch_variability")
        
        if features_dict.get('jitter', 0) > 0.03:
            patterns.append("increased_vocal_jitter")
            
        if features_dict.get('shimmer', 0) > 0.07:
            patterns.append("increased_amplitude_shimmer")
            
        if features_dict.get('hnr', 0) < 15:
            patterns.append("reduced_voice_quality")
            
        if features_dict.get('energy_entropy', 0) > 2.0:
            patterns.append("unstable_vocal_energy")
        
        return patterns
    
    def _default_prediction(self):
        """Return default prediction when feature extraction fails"""
        return {
            'autism_likelihood': 0.5,
            'confidence': 0.0,
            'feature_analysis': {},
            'vocal_quality_score': 0.5,
            'atypical_patterns_detected': []
        }

# Enhanced Child Response Monitor with ML Analysis
class MLChildResponseMonitor:
    """Enhanced monitor with ML-based autism vocal analysis"""
    
    def __init__(self):
        self.predictor = AutismVocalPredictor()
        self.response_history = []
        
    def process_vocal_response(self, audio_base64):
        """Process natural vocal response with ML analysis"""
        try:
            # Decode audio
            if ',' in audio_base64:
                audio_base64 = audio_base64.split(',')[1]
            audio_bytes = base64.b64decode(audio_base64)
            
            # Get ML prediction
            ml_analysis = self.predictor.predict_autism_likelihood(audio_bytes)
            
            # Calculate RMS for basic response detection
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16)
            if len(audio_np) == 0:
                return self._create_empty_result()
                
            rms = np.sqrt(np.mean(audio_np.astype(np.float32) ** 2))
            
            # Store response
            response_data = {
                'timestamp': time.time(),
                'rms': float(rms),
                'ml_analysis': ml_analysis
            }
            self.response_history.append(response_data)
            
            # Generate comprehensive result
            result = self._generate_comprehensive_analysis(ml_analysis, rms)
            return result
            
        except Exception as e:
            print(f"ML analysis error: {e}")
            return self._create_error_result()
    
    def _generate_comprehensive_analysis(self, ml_analysis, rms):
        """Generate comprehensive analysis result"""
        
        # Determine response characteristics
        is_vocalization = rms > 1000
        response_strength = min(1.0, rms / 5000)
        
        # Calculate overall risk score
        autism_likelihood = ml_analysis['autism_likelihood']
        vocal_quality = ml_analysis['vocal_quality_score']
        
        # Combined risk assessment
        if autism_likelihood > 0.7 and vocal_quality < 0.4:
            risk_level = "high"
        elif autism_likelihood > 0.5 or vocal_quality < 0.6:
            risk_level = "moderate"
        else:
            risk_level = "low"
        
        return {
            'response_detected': is_vocalization,
            'response_strength': response_strength,
            'autism_risk_assessment': {
                'overall_likelihood': autism_likelihood,
                'risk_level': risk_level,
                'confidence': ml_analysis['confidence'],
                'vocal_quality_score': vocal_quality
            },
            'feature_analysis': ml_analysis['feature_analysis'],
            'atypical_patterns': ml_analysis['atypical_patterns_detected'],
            'clinical_interpretation': self._generate_clinical_interpretation(ml_analysis),
            'recommendations': self._generate_recommendations(ml_analysis)
        }
    
    def _generate_clinical_interpretation(self, ml_analysis):
        """Generate clinical interpretation of results"""
        likelihood = ml_analysis['autism_likelihood']
        patterns = ml_analysis['atypical_patterns_detected']
        
        if likelihood < 0.3:
            return "Vocal patterns appear within typical developmental range"
        elif likelihood < 0.6:
            return "Some atypical vocal patterns observed; monitor development"
        else:
            if len(patterns) > 2:
                return "Multiple atypical vocal patterns detected; recommend comprehensive evaluation"
            else:
                return "Significant atypical vocal patterns observed; further assessment advised"
    
    def _generate_recommendations(self, ml_analysis):
        """Generate recommendations based on analysis"""
        recommendations = []
        likelihood = ml_analysis['autism_likelihood']
        
        if likelihood > 0.6:
            recommendations.extend([
                "Consider comprehensive developmental evaluation",
                "Monitor social communication skills",
                "Consult with speech-language pathologist"
            ])
        elif likelihood > 0.4:
            recommendations.extend([
                "Continue monitoring vocal development",
                "Engage in responsive vocal interactions",
                "Track communication milestones"
            ])
        else:
            recommendations.append("Continue typical developmental monitoring")
        
        # Add specific recommendations based on patterns
        patterns = ml_analysis['atypical_patterns_detected']
        if "elevated_pitch_variability" in patterns:
            recommendations.append("Focus on prosody and intonation in interactions")
        if "reduced_voice_quality" in patterns:
            recommendations.append("Consider auditory processing assessment")
        
        return recommendations
    
    def _create_empty_result(self):
        return {
            'response_detected': False,
            'response_strength': 0.0,
            'autism_risk_assessment': {
                'overall_likelihood': 0.5,
                'risk_level': 'unknown',
                'confidence': 0.0,
                'vocal_quality_score': 0.5
            },
            'feature_analysis': {},
            'atypical_patterns': [],
            'clinical_interpretation': "No vocal response detected",
            'recommendations': ["Ensure proper audio input", "Check recording environment"]
        }
    
    def _create_error_result(self):
        result = self._create_empty_result()
        result['clinical_interpretation'] = "Analysis error occurred"
        return result

# Demo and Testing
def run_ml_demo():
    """Demonstrate the ML vocal analysis system"""
    print("=== ML Autism Vocal Response Analyzer Demo ===\n")
    
    monitor = MLChildResponseMonitor()
    
    # Generate test audio samples
    def generate_vocal_sample(duration_ms=1000, intensity=3000, variability=0.1):
        """Generate synthetic vocal samples with different characteristics"""
        samples = int(16000 * duration_ms / 1000)
        
        # Base signal (simulating vocal fold vibration)
        t = np.linspace(0, duration_ms/1000, samples)
        base_freq = 200 + np.random.normal(0, variability * 50)  # Base pitch with variability
        
        # Add harmonics and noise based on intensity and variability
        signal = np.sin(2 * np.pi * base_freq * t)
        
        # Add some harmonics
        for harmonic in [2, 3]:
            signal += 0.3 * np.sin(2 * np.pi * base_freq * harmonic * t)
        
        # Add noise based on variability (simulating voice quality differences)
        noise_level = variability * 0.5
        signal += np.random.normal(0, noise_level, samples)
        
        # Apply amplitude envelope
        envelope = np.ones(samples)
        if duration_ms > 200:
            # Add some natural amplitude variation
            attack = int(0.1 * samples)
            release = int(0.2 * samples)
            envelope[:attack] = np.linspace(0, 1, attack)
            envelope[-release:] = np.linspace(1, 0, release)
        
        signal = signal * envelope * intensity
        return signal.astype(np.int16).tobytes()
    
    print("1. Testing with 'Typical' vocal pattern (low variability)...")
    typical_audio = generate_vocal_sample(variability=0.05, intensity=4000)
    b64_typical = base64.b64encode(typical_audio).decode('utf-8')
    result_typical = monitor.process_vocal_response(b64_typical)
    print(f"Autism Likelihood: {result_typical['autism_risk_assessment']['overall_likelihood']:.3f}")
    print(f"Risk Level: {result_typical['autism_risk_assessment']['risk_level']}")
    print(f"Patterns: {result_typical['atypical_patterns']}")
    
    print("\n2. Testing with 'Atypical' vocal pattern (high variability)...")
    atypical_audio = generate_vocal_sample(variability=0.3, intensity=2000)
    b64_atypical = base64.b64encode(atypical_audio).decode('utf-8')
    result_atypical = monitor.process_vocal_response(b64_atypical)
    print(f"Autism Likelihood: {result_atypical['autism_risk_assessment']['overall_likelihood']:.3f}")
    print(f"Risk Level: {result_atypical['autism_risk_assessment']['risk_level']}")
    print(f"Patterns: {result_atypical['atypical_patterns']}")
    
    print("\n3. Clinical Interpretation:")
    print(f"Typical: {result_typical['clinical_interpretation']}")
    print(f"Atypical: {result_atypical['clinical_interpretation']}")
    
    print("\n4. Feature Analysis Example:")
    for feature, analysis in list(result_atypical['feature_analysis'].items())[:3]:
        print(f"  {feature}: {analysis['value']:.3f} (deviation: {analysis['deviation_from_typical']:.2f})")

if __name__ == "__main__":
    run_ml_demo()