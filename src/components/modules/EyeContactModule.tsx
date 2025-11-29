import React, { useEffect, useRef, useState } from 'react';
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Eye, Video, Cpu } from 'lucide-react';
import { useGazeTrackerML } from '@/hooks/useGazeTracker';

interface EyeContactData {
    eye_contact_score: 0 | 1 | 2;
    duration_seconds: number;
    raw_metrics?: any;
}

interface EyeContactModuleProps {
    onComplete: (data: EyeContactData) => void;
}

export const EyeContactModule: React.FC<EyeContactModuleProps> = ({ onComplete }) => {
    // Use the client-side gaze tracker hook
    const { videoRef, gazeData, isInitialized, startTracking, stopTracking } = useGazeTrackerML();

    const [isRecording, setIsRecording] = useState(false);
    const [timeLeft, setTimeLeft] = useState(60);

    // Local Metrics Accumulator
    const metricsRef = useRef({
        totalFrames: 0,
        framesFaceDetected: 0,
        framesSocialSide: 0,
        framesGeometricSide: 0,
        sideSwitchCount: 0,
        startTime: 0,
        lastSide: 'CENTER' as string
    });

    useEffect(() => {
        // Start camera/tracking on mount
        startTracking();
        return () => {
            stopTracking();
        };
    }, [startTracking, stopTracking]);

    useEffect(() => {
        let interval: NodeJS.Timeout;

        if (isRecording && timeLeft > 0 && isInitialized) {
            if (metricsRef.current.startTime === 0) {
                metricsRef.current.startTime = Date.now();
            }

            interval = setInterval(() => {
                setTimeLeft((prev) => prev - 1);
            }, 1000);

            // Logic update loop (using gazeData)
            if (gazeData) {
                metricsRef.current.totalFrames++;
                metricsRef.current.framesFaceDetected++; // Assuming if we have gazeData, face is detected

                // Determine side based on gaze direction
                // Social = Left (User looking left), Geometric = Right (User looking right)
                // Note: GazeTracker returns 'LEFT', 'RIGHT', 'CENTER'
                if (gazeData.gazeDirection === 'LEFT') {
                    metricsRef.current.framesSocialSide++;
                } else if (gazeData.gazeDirection === 'RIGHT') {
                    metricsRef.current.framesGeometricSide++;
                }

                // Track switching
                if (gazeData.gazeDirection !== 'CENTER' && gazeData.gazeDirection !== 'BLINK') {
                    if (metricsRef.current.lastSide !== 'CENTER' && metricsRef.current.lastSide !== gazeData.gazeDirection) {
                        metricsRef.current.sideSwitchCount++;
                    }
                    metricsRef.current.lastSide = gazeData.gazeDirection;
                }
            }

        } else if (timeLeft === 0 && isRecording) {
            finishTest();
        }

        return () => {
            clearInterval(interval);
        };
    }, [isRecording, timeLeft, isInitialized, gazeData]);

    const handleStart = () => {
        setIsRecording(true);
        setTimeLeft(60);
        metricsRef.current = {
            totalFrames: 0,
            framesFaceDetected: 0,
            framesSocialSide: 0,
            framesGeometricSide: 0,
            sideSwitchCount: 0,
            startTime: Date.now(),
            lastSide: 'CENTER'
        };
    };

    const finishTest = () => {
        setIsRecording(false);
        const duration = (Date.now() - metricsRef.current.startTime) / 1000;

        onComplete({
            eye_contact_score: 0, // Placeholder logic
            duration_seconds: duration,
            raw_metrics: {
                ...metricsRef.current,
                durationSec: duration,
                endTime: Date.now()
            }
        });
    };

    return (
        <Card className="w-full max-w-4xl mx-auto">
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <Eye className="w-6 h-6 text-blue-500" />
                    Visual Preference (Client-Side AI)
                    {isInitialized ? (
                        <span className="text-xs bg-green-100 text-green-800 px-2 py-1 rounded flex items-center gap-1">
                            <Cpu className="w-3 h-3" /> Ready
                        </span>
                    ) : (
                        <span className="text-xs bg-yellow-100 text-yellow-800 px-2 py-1 rounded flex items-center gap-1">
                            <Cpu className="w-3 h-3" /> Loading Model...
                        </span>
                    )}
                </CardTitle>
            </CardHeader>
            <CardContent className="space-y-6">

                <div className="relative aspect-video bg-black rounded-lg overflow-hidden flex">
                    {isRecording && (
                        <div className="absolute inset-0 z-10 flex opacity-80 pointer-events-none">
                            <div className="w-1/2 h-full bg-blue-100 flex items-center justify-center border-r-2 border-white">
                                <div className="text-6xl animate-bounce">👶</div>
                            </div>
                            <div className="w-1/2 h-full bg-yellow-100 flex items-center justify-center">
                                <div className="text-6xl animate-spin">🔷</div>
                            </div>
                        </div>
                    )}

                    {/* Video Element managed by useGazeTracker */}
                    <video
                        ref={videoRef}
                        autoPlay
                        playsInline
                        muted
                        className="w-full h-full object-cover transform scale-x-[-1]" // Mirror view
                    />

                    {isRecording && gazeData && (
                        <div className="absolute bottom-2 left-2 z-20 bg-black/50 text-white text-xs p-2 rounded">
                            Gaze: <span className="font-bold text-yellow-300">{gazeData.gazeDirection}</span> <br />
                            Blink: {gazeData.blinkDetected ? "YES" : "No"}
                        </div>
                    )}

                    {!isInitialized && (
                        <div className="absolute inset-0 flex items-center justify-center text-white z-20 bg-black/50">
                            <Video className="w-12 h-12 mb-2 animate-pulse" />
                            <p>Initializing Face Mesh...</p>
                        </div>
                    )}

                    {isRecording && (
                        <div className="absolute top-4 right-4 z-30 bg-red-500 text-white px-3 py-1 rounded-full animate-pulse">
                            {timeLeft}s
                        </div>
                    )}
                </div>

                <div className="space-y-4">
                    <p className="text-gray-700">
                        <strong>Instructions:</strong>
                        The AI tracks eye movement directly in your browser. No data is sent to a server.
                    </p>

                    {!isRecording ? (
                        <Button onClick={handleStart} disabled={!isInitialized} className="w-full">
                            {isInitialized ? "Start Client-Side Test (60s)" : "Loading AI Model..."}
                        </Button>
                    ) : (
                        <Button onClick={finishTest} variant="destructive" className="w-full">
                            Complete Early
                        </Button>
                    )}
                </div>
            </CardContent>
        </Card>
    );
};