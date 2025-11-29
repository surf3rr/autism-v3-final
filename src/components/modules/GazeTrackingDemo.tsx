import React from 'react';
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Eye, Play, Square } from 'lucide-react';
import { useGazeTrackerML } from '../../hooks/useGazeTracker';

export const GazeTrackingDemo: React.FC = () => {
    const { videoRef, gazeData, isInitialized, startTracking, stopTracking } = useGazeTrackerML();

    return (
        <Card className="w-full max-w-3xl mx-auto">
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <Eye className="w-6 h-6 text-blue-500" />
                    Client-Side Gaze Tracking (MediaPipe)
                </CardTitle>
            </CardHeader>
            <CardContent className="space-y-6">
                <div className="relative aspect-video bg-black rounded-lg overflow-hidden">
                    <video
                        ref={videoRef}
                        className="w-full h-full object-cover transform scale-x-[-1]" // keep mirrored for user feel
                        playsInline
                        muted
                    />

                    {/* Overlay Info */}
                    {gazeData && (
                        <div className="absolute top-4 left-4 bg-black/60 text-white p-4 rounded-lg backdrop-blur-sm">
                            <div className="space-y-2 font-mono text-sm">
                                <div className="flex items-center gap-2">
                                    <span className="text-gray-400">Direction:</span>
                                    <span className={`font-bold ${gazeData.gazeDirection === 'CENTER' ? 'text-green-400' :
                                        gazeData.gazeDirection === 'BLINK' ? 'text-yellow-400' : 'text-blue-400'
                                        }`}>
                                        {gazeData.gazeDirection}
                                    </span>
                                </div>

                                <div className="flex items-center gap-2">
                                    <span className="text-gray-400">Blink:</span>
                                    <span className={gazeData.blinkDetected ? 'text-red-400' : 'text-green-400'}>
                                        {gazeData.blinkDetected ? 'YES' : 'NO'}
                                    </span>
                                </div>

                                <div className="flex items-center gap-2">
                                    <span className="text-gray-400">Head Yaw:</span>
                                    <span>{gazeData.headYaw.toFixed(3)}</span>
                                </div>

                                <div className="mt-2 pt-2 border-t border-gray-700">
                                    <div className="text-xs text-gray-500 mb-1">Eye Openness</div>
                                    <div className="flex gap-4">
                                        <div>L: {gazeData.leftEyeOpenness.toFixed(3)}</div>
                                        <div>R: {gazeData.rightEyeOpenness.toFixed(3)}</div>
                                    </div>
                                </div>
                            </div>
                        </div>
                    )}

                    {!isInitialized && (
                        <div className="absolute inset-0 flex items-center justify-center bg-gray-900/80">
                            <p className="text-white text-lg">Camera Stopped</p>
                        </div>
                    )}
                </div>

                <div className="flex justify-center gap-4">
                    {!isInitialized ? (
                        <Button onClick={startTracking} className="w-32 gap-2">
                            <Play className="w-4 h-4" /> Start
                        </Button>
                    ) : (
                        <Button onClick={stopTracking} variant="destructive" className="w-32 gap-2">
                            <Square className="w-4 h-4" /> Stop
                        </Button>
                    )}
                </div>

                <div className="bg-blue-50 p-4 rounded-lg text-sm text-blue-800">
                    <p className="font-semibold mb-1">How it works:</p>
                    <ul className="list-disc list-inside space-y-1">
                        <li>Runs 100% in your browser using MediaPipe Face Mesh.</li>
                        <li>Tracks iris relative to eye center to determine LEFT/CENTER/RIGHT.</li>
                        <li>Calculates Eye Aspect Ratio (EAR) to detect blinks.</li>
                        <li>No data is sent to any server.</li>
                    </ul>
                </div>
            </CardContent>
        </Card>
    );
};
