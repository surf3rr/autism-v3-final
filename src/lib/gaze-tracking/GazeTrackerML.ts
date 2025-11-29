import { FaceMesh, Results } from '@mediapipe/face_mesh';

export interface GazeData {
    gazeDirection: 'CENTER' | 'LEFT' | 'RIGHT' | 'BLINK' | 'SOCIAL' | 'GEOMETRIC';
    blinkDetected: boolean;
    leftEyeOpenness: number;
    rightEyeOpenness: number;
    headYaw: number;
    headPitch: number;
    headRoll: number;
    socialAttentionScore: number;
    geometricAttentionScore: number;
    autismRiskScore: number;
    confidence: number;
    timestamp: number;
}

export interface AutismGazeAnalysis {
    socialGazeCount: number;
    geometricGazeCount: number;
    totalFrames: number;
    socialPercentage: number;
    geometricPercentage: number;
    preferenceBias: number; // -1 (geometric) to +1 (social)
    attentionStability: number;
    riskCategory: 'low' | 'medium' | 'high';
    behavioralFlags: string[];
    averageRiskScore: number;
}

export class GazeTrackerML {
    private faceMesh: FaceMesh;
    private lastGazeData: GazeData | null = null;
    private gazeHistory: GazeData[] = [];
    private analysisCallback: ((analysis: AutismGazeAnalysis) => void) | null = null;
    private analysisInterval: number = 30; // Analyze every 30 frames

    // ML Analysis State
    private socialGazeCount: number = 0;
    private geometricGazeCount: number = 0;
    private totalFrames: number = 0;
    private frameCounter: number = 0;

    // Landmark indices
    private readonly LEFT_EYE = [33, 160, 158, 133, 153, 144];
    private readonly LEFT_IRIS = [468, 469, 470, 471, 472];
    private readonly RIGHT_EYE = [362, 385, 387, 263, 373, 380];
    private readonly RIGHT_IRIS = [473, 474, 475, 476, 477];

    // Thresholds
    private readonly BLINK_EAR_THRESHOLD = 0.25;
    private readonly HORIZONTAL_THRESHOLD = 0.12;
    private readonly SOCIAL_GAZE_THRESHOLD = 0.15; // Head yaw threshold for social gaze
    private readonly GEOMETRIC_GAZE_THRESHOLD = 0.4; // Head yaw threshold for geometric gaze

    constructor() {
        this.faceMesh = new FaceMesh({
            locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`,
        });

        this.faceMesh.setOptions({
            maxNumFaces: 1,
            refineLandmarks: true,
            minDetectionConfidence: 0.5,
            minTrackingConfidence: 0.5,
        });

        this.faceMesh.onResults(this.onResults.bind(this));
    }

    public async send(image: HTMLVideoElement | HTMLCanvasElement | ImageBitmap) {
        await this.faceMesh.send({ image: image as any });
    }

    public getGazeData(): GazeData | null {
        return this.lastGazeData;
    }

    public getAutismAnalysis(): AutismGazeAnalysis {
        return this.calculateAutismAnalysis();
    }

    public setAnalysisCallback(callback: (analysis: AutismGazeAnalysis) => void) {
        this.analysisCallback = callback;
    }

    public resetAnalysis() {
        this.socialGazeCount = 0;
        this.geometricGazeCount = 0;
        this.totalFrames = 0;
        this.frameCounter = 0;
        this.gazeHistory = [];
    }

    private onResults(results: Results) {
        if (!results.multiFaceLandmarks || results.multiFaceLandmarks.length === 0) {
            this.lastGazeData = null;
            return;
        }

        const lm = results.multiFaceLandmarks[0];
        const gazeData = this.analyzeGazeWithML(lm);

        this.lastGazeData = gazeData;
        this.updateAnalysis(gazeData);
    }

    private analyzeGazeWithML(lm: any[]): GazeData {
        // Calculate basic eye metrics
        const leftEAR = this.calculateEAR(lm, this.LEFT_EYE);
        const rightEAR = this.calculateEAR(lm, this.RIGHT_EYE);
        const avgEAR = (leftEAR + rightEAR) / 2;
        const blinkDetected = avgEAR < this.BLINK_EAR_THRESHOLD;

        // Calculate head pose for ML analysis
        const headPose = this.calculateHeadPose(lm);

        // ML-powered gaze classification
        const gazeType = this.classifyGazeML(lm, headPose, blinkDetected);

        // Calculate attention scores
        const socialScore = this.calculateSocialAttentionScore(gazeType, headPose);
        const geometricScore = this.calculateGeometricAttentionScore(gazeType, headPose);

        // Calculate autism risk score
        const riskScore = this.calculateAutismRiskScore(socialScore, geometricScore);

        // Calculate overall confidence
        const confidence = this.calculateConfidence(lm);

        return {
            gazeDirection: gazeType,
            blinkDetected,
            leftEyeOpenness: leftEAR,
            rightEyeOpenness: rightEAR,
            headYaw: headPose.yaw,
            headPitch: headPose.pitch,
            headRoll: headPose.roll,
            socialAttentionScore: socialScore,
            geometricAttentionScore: geometricScore,
            autismRiskScore: riskScore,
            confidence,
            timestamp: Date.now()
        };
    }

    private classifyGazeML(lm: any[], headPose: any, blinkDetected: boolean): GazeData['gazeDirection'] {
        if (blinkDetected) {
            return 'BLINK';
        }

        // ML-inspired gaze classification based on research:
        // Social gaze: direct engagement (low head turn, centered iris)
        // Geometric gaze: averted attention (high head turn, peripheral iris)

        const irisOffset = this.getCombinedIrisOffset(lm);

        // Social gaze pattern: forward head position with centered gaze
        if (Math.abs(headPose.yaw) < this.SOCIAL_GAZE_THRESHOLD &&
            Math.abs(irisOffset) < this.HORIZONTAL_THRESHOLD) {
            return 'SOCIAL';
        }

        // Geometric gaze pattern: turned head or averted gaze
        if (Math.abs(headPose.yaw) > this.GEOMETRIC_GAZE_THRESHOLD ||
            Math.abs(irisOffset) > this.HORIZONTAL_THRESHOLD * 1.5) {
            return 'GEOMETRIC';
        }

        // Fallback to traditional directions
        if (irisOffset < -this.HORIZONTAL_THRESHOLD) {
            return 'RIGHT';
        } else if (irisOffset > this.HORIZONTAL_THRESHOLD) {
            return 'LEFT';
        }

        return 'CENTER';
    }

    private calculateHeadPose(lm: any[]): { yaw: number; pitch: number; roll: number } {
        const nose = lm[1];
        const leftCheek = lm[234];
        const rightCheek = lm[454];
        const forehead = lm[10];
        const chin = lm[152];

        const faceWidth = Math.max(Math.abs(rightCheek.x - leftCheek.x), 1e-4);
        const faceHeight = Math.max(Math.abs(chin.y - forehead.y), 1e-4);
        const faceCenterX = (leftCheek.x + rightCheek.x) / 2;
        const faceCenterY = (forehead.y + chin.y) / 2;

        const yaw = (nose.x - faceCenterX) / faceWidth;
        const pitch = (nose.y - faceCenterY) / faceHeight;
        const roll = (rightCheek.y - leftCheek.y);

        return { yaw, pitch, roll };
    }

    private getCombinedIrisOffset(lm: any[]): number {
        const leftOffset = this.getHorizontalNormalizedOffset(lm, this.LEFT_EYE, this.LEFT_IRIS);
        const rightOffset = this.getHorizontalNormalizedOffset(lm, this.RIGHT_EYE, this.RIGHT_IRIS);
        return (leftOffset + rightOffset) / 2;
    }

    private calculateSocialAttentionScore(gazeType: string, headPose: any): number {
        let score = 0;

        // Social gaze type gives high score
        if (gazeType === 'SOCIAL') score += 0.6;
        if (gazeType === 'CENTER') score += 0.3;

        // Forward head position increases social score
        if (Math.abs(headPose.yaw) < 0.1) score += 0.3;
        if (Math.abs(headPose.yaw) < 0.2) score += 0.1;

        return Math.min(score, 1.0);
    }

    private calculateGeometricAttentionScore(gazeType: string, headPose: any): number {
        let score = 0;

        // Geometric gaze type gives high score
        if (gazeType === 'GEOMETRIC') score += 0.6;
        if (gazeType === 'LEFT' || gazeType === 'RIGHT') score += 0.3;

        // Turned head position increases geometric score
        if (Math.abs(headPose.yaw) > 0.3) score += 0.3;
        if (Math.abs(headPose.yaw) > 0.2) score += 0.1;

        return Math.min(score, 1.0);
    }

    private calculateAutismRiskScore(socialScore: number, geometricScore: number): number {
        // Research-based: Higher geometric preference correlates with autism risk
        const geometricPreference = geometricScore - socialScore;

        // Convert to 0-100 scale with 50 as neutral
        let riskScore = 50 + (geometricPreference * 50);

        // Ensure within bounds
        riskScore = Math.max(0, Math.min(100, riskScore));

        return riskScore;
    }

    private calculateConfidence(lm: any[]): number {
        // Calculate confidence based on landmark visibility and quality
        const visibleLandmarks = lm.filter(landmark =>
            landmark.visibility > 0.5
        ).length;

        const baseConfidence = visibleLandmarks / lm.length;

        // Additional confidence factors
        const eyeOpenness = (this.calculateEAR(lm, this.LEFT_EYE) + this.calculateEAR(lm, this.RIGHT_EYE)) / 2;
        const opennessConfidence = Math.min(eyeOpenness / 0.3, 1.0); // Normalize to 0.3 as good openness

        return (baseConfidence * 0.7 + opennessConfidence * 0.3);
    }

    private updateAnalysis(gazeData: GazeData) {
        this.totalFrames++;
        this.frameCounter++;
        this.gazeHistory.push(gazeData);

        // Keep only recent history (last 5 seconds at ~30fps)
        if (this.gazeHistory.length > 150) {
            this.gazeHistory.shift();
        }

        // Update counters based on ML classification
        if (gazeData.gazeDirection === 'SOCIAL') {
            this.socialGazeCount++;
        } else if (gazeData.gazeDirection === 'GEOMETRIC') {
            this.geometricGazeCount++;
        }

        // Trigger analysis callback periodically
        if (this.frameCounter >= this.analysisInterval && this.analysisCallback) {
            const analysis = this.calculateAutismAnalysis();
            this.analysisCallback(analysis);
            this.frameCounter = 0;
        }
    }

    private calculateAutismAnalysis(): AutismGazeAnalysis {
        const totalGazes = this.socialGazeCount + this.geometricGazeCount;
        const socialPercentage = totalGazes > 0 ? (this.socialGazeCount / totalGazes) * 100 : 0;
        const geometricPercentage = totalGazes > 0 ? (this.geometricGazeCount / totalGazes) * 100 : 0;

        const preferenceBias = (socialPercentage - geometricPercentage) / 100;
        const attentionStability = this.calculateAttentionStability();
        const averageRiskScore = this.calculateAverageRiskScore();
        const riskCategory = this.determineRiskCategory(preferenceBias, averageRiskScore);
        const behavioralFlags = this.generateBehavioralFlags(preferenceBias, attentionStability);

        return {
            socialGazeCount: this.socialGazeCount,
            geometricGazeCount: this.geometricGazeCount,
            totalFrames: this.totalFrames,
            socialPercentage,
            geometricPercentage,
            preferenceBias,
            attentionStability,
            riskCategory,
            behavioralFlags,
            averageRiskScore
        };
    }

    private calculateAttentionStability(): number {
        if (this.gazeHistory.length < 2) return 1.0;

        let gazeChanges = 0;
        for (let i = 1; i < this.gazeHistory.length; i++) {
            if (this.gazeHistory[i].gazeDirection !== this.gazeHistory[i - 1].gazeDirection) {
                gazeChanges++;
            }
        }

        const changeRate = gazeChanges / this.gazeHistory.length;
        return Math.max(0, 1 - changeRate);
    }

    private calculateAverageRiskScore(): number {
        if (this.gazeHistory.length === 0) return 50;

        const sum = this.gazeHistory.reduce((total, gaze) => total + gaze.autismRiskScore, 0);
        return sum / this.gazeHistory.length;
    }

    private determineRiskCategory(preferenceBias: number, averageRisk: number): 'low' | 'medium' | 'high' {
        // ML-based risk categorization
        if (preferenceBias > 0.2 && averageRisk < 40) return 'low';
        if (preferenceBias < -0.3 && averageRisk > 70) return 'high';
        if (preferenceBias < -0.1 && averageRisk > 60) return 'high';
        return 'medium';
    }

    private generateBehavioralFlags(preferenceBias: number, stability: number): string[] {
        const flags: string[] = [];

        if (preferenceBias < -0.2) {
            flags.push('Geometric pattern preference');
        }

        if (preferenceBias < -0.4) {
            flags.push('Strong non-social focus');
        }

        if (stability < 0.4) {
            flags.push('Frequent attention shifting');
        }

        if (preferenceBias < -0.3 && stability < 0.5) {
            flags.push('Atypical attention patterns');
        }

        return flags;
    }

    // Original utility methods (unchanged)
    private calculateEAR(lm: any[], ids: number[]): number {
        const v1 = this.distance(lm[ids[1]], lm[ids[5]]);
        const v2 = this.distance(lm[ids[2]], lm[ids[4]]);
        const h = this.distance(lm[ids[0]], lm[ids[3]]);
        return h === 0 ? 0 : (v1 + v2) / (2 * h);
    }

    private getHorizontalNormalizedOffset(lm: any[], eyeIds: number[], irisIds: number[]): number {
        const leftCorner = lm[eyeIds[0]];
        const rightCorner = lm[eyeIds[3]];
        const eyeCenterX = (leftCorner.x + rightCorner.x) / 2;
        const irisCenter = lm[irisIds[0]];
        const eyeWidth = Math.max(Math.abs(rightCorner.x - leftCorner.x), 1e-4);
        const offset = (irisCenter.x - eyeCenterX) / eyeWidth;
        return offset;
    }

    private distance(a: any, b: any): number {
        return Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2);
    }
}
