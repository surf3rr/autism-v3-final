// components/GazeTrackingMLDemo.tsx
import React from 'react';
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { Eye, Play, Square, Brain, AlertTriangle, CheckCircle } from 'lucide-react';
import { useGazeTrackerML } from '@/hooks/useGazeTracker';

export const GazeTrackingMLDemo: React.FC = () => {
    const {
        videoRef,
        gazeData,
        analysis,
        isInitialized,
        isTracking,
        startTracking,
        stopTracking
    } = useGazeTrackerML();

    return (
        <Card className="w-full max-w-4xl mx-auto border-2 border-blue-200">
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <Brain className="w-6 h-6 text-blue-500" />
                    ML Gaze Pattern Analysis for Autism Screening
                    <span className="text-xs bg-blue-100 text-blue-800 px-2 py-1 rounded">
                        AI Powered
                    </span>
                </CardTitle>
            </CardHeader>
            <CardContent className="space-y-6">
                {/* Real-time Analysis Dashboard */}
                {analysis && (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4 p-4 bg-gradient-to-r from-blue-50 to-purple-50 rounded-lg">
                        <div>
                            <h4 className="font-semibold text-gray-800 mb-2">Pattern Analysis</h4>
                            <div className="space-y-2 text-sm">
                                <div className="flex justify-between">
                                    <span>Social Gazes:</span>
                                    <span className="text-green-600">
                                        {analysis.socialGazeCount} ({analysis.socialPercentage.toFixed(1)}%)
                                    </span>
                                </div>
                                <div className="flex justify-between">
                                    <span>Geometric Gazes:</span>
                                    <span className="text-blue-600">
                                        {analysis.geometricGazeCount} ({analysis.geometricPercentage.toFixed(1)}%)
                                    </span>
                                </div>
                                <div className="flex justify-between">
                                    <span>Preference Bias:</span>
                                    <span className={analysis.preferenceBias > 0 ? 'text-green-600' : 'text-red-600'}>
                                        {(analysis.preferenceBias * 100).toFixed(1)}%
                                    </span>
                                </div>
                                <div className="flex justify-between">
                                    <span>Attention Stability:</span>
                                    <span>{(analysis.attentionStability * 100).toFixed(1)}%</span>
                                </div>
                            </div>
                        </div>

                        <div>
                            <h4 className="font-semibold text-gray-800 mb-2">Risk Assessment</h4>
                            <div className={`inline-flex items-center px-3 py-1 rounded-full text-sm font-medium ${analysis.riskCategory === 'low'
                                ? 'bg-green-100 text-green-800'
                                : analysis.riskCategory === 'medium'
                                    ? 'bg-yellow-100 text-yellow-800'
                                    : 'bg-red-100 text-red-800'
                                }`}>
                                {analysis.riskCategory === 'low' && <CheckCircle className="w-4 h-4 mr-1" />}
                                {analysis.riskCategory === 'medium' && <AlertTriangle className="w-4 h-4 mr-1" />}
                                {analysis.riskCategory === 'high' && <AlertTriangle className="w-4 h-4 mr-1" />}
                                {analysis.riskCategory.toUpperCase()} RISK
                            </div>

                            <div className="mt-2 text-sm">
                                <div className="flex justify-between">
                                    <span>Average Risk Score:</span>
                                    <span className={
                                        analysis.averageRiskScore < 40 ? 'text-green-600' :
                                            analysis.averageRiskScore < 70 ? 'text-yellow-600' : 'text-red-600'
                                    }>
                                        {analysis.averageRiskScore.toFixed(1)}
                                    </span>
                                </div>
                            </div>

                            {analysis.behavioralFlags.length > 0 && (
                                <div className="mt-2">
                                    <div className="text-xs text-gray-600 mb-1">Behavioral Flags:</div>
                                    <div className="space-y-1">
                                        {analysis.behavioralFlags.map((flag, index) => (
                                            <div key={index} className="text-xs bg-red-50 text-red-700 px-2 py-1 rounded">
                                                {flag}
                                            </div>
                                        ))}
                                    </div>
                                </div>
                            )}
                        </div>
                    </div>
                )}

                {/* Gaze Distribution Visual */}
                {analysis && (
                    <div className="grid grid-cols-2 gap-4">
                        <div className="text-center p-3 bg-green-50 rounded-lg">
                            <div className="text-2xl font-bold text-green-600">{analysis.socialGazeCount}</div>
                            <div className="text-sm text-green-800">Social Gazes</div>
                            <Progress value={analysis.socialPercentage} className="mt-2 bg-green-200" />
                            <div className="text-xs text-green-600 mt-1">{analysis.socialPercentage.toFixed(1)}%</div>
                        </div>
                        <div className="text-center p-3 bg-blue-50 rounded-lg">
                            <div className="text-2xl font-bold text-blue-600">{analysis.geometricGazeCount}</div>
                            <div className="text-sm text-blue-800">Geometric Gazes</div>
                            <Progress value={analysis.geometricPercentage} className="mt-2 bg-blue-200" />
                            <div className="text-xs text-blue-600 mt-1">{analysis.geometricPercentage.toFixed(1)}%</div>
                        </div>
                    </div>
                )}

                {/* Video Feed */}
                <div className="relative aspect-video bg-black rounded-lg overflow-hidden">
                    <video
                        ref={videoRef}
                        className="w-full h-full object-cover transform scale-x-[-1]"
                        playsInline
                        muted
                        autoPlay
                    />

                    {/* Real-time Gaze Overlay */}
                    {gazeData && (
                        <div className="absolute top-4 left-4 bg-black/70 text-white p-4 rounded-lg backdrop-blur-sm">
                            <div className="space-y-2 font-mono text-sm">
                                <div className="flex items-center gap-2">
                                    <span className="text-gray-400">Gaze Type:</span>
                                    <span className={`font-bold ${gazeData.gazeDirection === 'SOCIAL'
                                        ? 'text-green-400'
                                        : gazeData.gazeDirection === 'GEOMETRIC'
                                            ? 'text-blue-400'
                                            : gazeData.gazeDirection === 'BLINK'
                                                ? 'text-yellow-400'
                                                : 'text-gray-400'
                                        }`}>
                                        {gazeData.gazeDirection}
                                    </span>
                                </div>

                                <div className="flex items-center gap-2">
                                    <span className="text-gray-400">Risk Score:</span>
                                    <span className={
                                        gazeData.autismRiskScore < 40 ? 'text-green-400' :
                                            gazeData.autismRiskScore < 70 ? 'text-yellow-400' : 'text-red-400'
                                    }>
                                        {gazeData.autismRiskScore.toFixed(1)}
                                    </span>
                                </div>

                                <div className="flex items-center gap-2">
                                    <span className="text-gray-400">Confidence:</span>
                                    <span>{(gazeData.confidence * 100).toFixed(1)}%</span>
                                </div>

                                <div className="mt-2 pt-2 border-t border-gray-700">
                                    <div className="text-xs text-gray-500 mb-1">Attention Scores</div>
                                    <div className="flex gap-4">
                                        <div className="text-green-400">S: {gazeData.socialAttentionScore.toFixed(2)}</div>
                                        <div className="text-blue-400">G: {gazeData.geometricAttentionScore.toFixed(2)}</div>
                                    </div>
                                </div>
                            </div>
                        </div>
                    )}

                    {/* Visual Stimulus Overlay */}
                    {isTracking && (
                        <div className="absolute inset-0 z-10 flex opacity-60 pointer-events-none">
                            <div className="w-1/2 h-full bg-green-100 flex items-center justify-center border-r-2 border-white">
                                <div className="text-4xl animate-pulse">👶</div>
                            </div>
                            <div className="w-1/2 h-full bg-blue-100 flex items-center justify-center">
                                <div className="text-4xl animate-spin">🔷</div>
                            </div>
                        </div>
                    )}

                    {!isInitialized && (
                        <div className="absolute inset-0 flex items-center justify-center bg-gray-900/80">
                            <p className="text-white text-lg">Camera Stopped - Start ML Analysis</p>
                        </div>
                    )}
                </div>

                {/* Control Buttons */}
                <div className="flex justify-center gap-4">
                    {!isTracking ? (
                        <Button onClick={startTracking} className="w-40 gap-2 bg-blue-600 hover:bg-blue-700">
                            <Brain className="w-4 h-4" /> Start ML Analysis
                        </Button>
                    ) : (
                        <Button onClick={stopTracking} variant="destructive" className="w-40 gap-2">
                            <Square className="w-4 h-4" /> Stop Analysis
                        </Button>
                    )}
                </div>

                {/* ML Explanation */}
                <div className="bg-gradient-to-r from-purple-50 to-blue-50 p-4 rounded-lg text-sm text-purple-800 border border-purple-200">
                    <p className="font-semibold mb-2">🧠 ML Autism Screening Analysis:</p>
                    <ul className="list-disc list-inside space-y-1">
                        <li><strong>Social Gaze:</strong> Direct eye contact, forward head position, centered gaze</li>
                        <li><strong>Geometric Gaze:</strong> Averted gaze, turned head, pattern-focused attention</li>
                        <li><strong>Risk Scoring:</strong> Based on geometric preference correlation with autism research</li>
                        <li><strong>Clinical Basis:</strong> Enhanced geometric pattern preference is established autism marker</li>
                    </ul>
                </div>
            </CardContent>
        </Card>
    );
};