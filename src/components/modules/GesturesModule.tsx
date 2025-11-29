import React, { useEffect, useRef, useState } from 'react';
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Hand, Wifi, Eye, Activity, MousePointer2 } from 'lucide-react';

interface GesturesData {
    gesture_joint_attention_score: 0 | 1 | 2;
    pointing_observed: boolean;
}

interface GesturesModuleProps {
    onComplete: (data: GesturesData) => void;
}

export const GesturesModule: React.FC<GesturesModuleProps> = ({ onComplete }) => {
    const videoRef = useRef<HTMLVideoElement>(null);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const wsRef = useRef<WebSocket | null>(null);

    const [stream, setStream] = useState<MediaStream | null>(null);
    const [isRecording, setIsRecording] = useState(false);
    const [timeLeft, setTimeLeft] = useState(20);
    const [isConnected, setIsConnected] = useState(false);
    const [feedback, setFeedback] = useState<any>(null);

    useEffect(() => {
        startCamera();
        connectWebSocket();
        return () => {
            stopCamera();
            if (wsRef.current) wsRef.current.close();
        };
    }, []);

    const connectWebSocket = () => {
        const wsUrl = import.meta.env.VITE_WS_URL || 'ws://localhost:8000';
        const ws = new WebSocket(`${wsUrl}/ws/analyze`);
        ws.onopen = () => setIsConnected(true);
        ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                setFeedback(data);
            } catch (e) {
                console.error("Error parsing WS message", e);
            }
        };
        ws.onclose = () => setIsConnected(false);
        wsRef.current = ws;
    };

    const startCamera = async () => {
        try {
            const mediaStream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: 640,
                    height: 480,
                    frameRate: { ideal: 30 }
                }
            });
            setStream(mediaStream);
            if (videoRef.current) {
                videoRef.current.srcObject = mediaStream;
            }
        } catch (err) {
            console.error("Error accessing camera:", err);
        }
    };

    const stopCamera = () => {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            setStream(null);
        }
    };

    useEffect(() => {
        let interval: NodeJS.Timeout;
        let frameId: number;

        if (isRecording && timeLeft > 0) {
            interval = setInterval(() => {
                setTimeLeft((prev) => prev - 1);
            }, 1000);

            const sendFrame = () => {
                if (videoRef.current && canvasRef.current && wsRef.current?.readyState === WebSocket.OPEN) {
                    const video = videoRef.current;
                    const canvas = canvasRef.current;
                    const ctx = canvas.getContext('2d');

                    if (ctx && video.readyState === 4) {
                        canvas.width = video.videoWidth;
                        canvas.height = video.videoHeight;
                        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

                        // Send frame for analysis
                        wsRef.current.send(JSON.stringify({
                            task: "gestures",
                            image: canvas.toDataURL('image/jpeg', 0.7)
                        }));
                    }
                }
                frameId = requestAnimationFrame(sendFrame);
            };
            sendFrame();

        } else if (timeLeft === 0 && isRecording) {
            finishTest();
        }

        return () => {
            clearInterval(interval);
            cancelAnimationFrame(frameId);
        };
    }, [isRecording, timeLeft]);

    const handleStart = () => {
        setIsRecording(true);
        setTimeLeft(20);
    };

    const finishTest = () => {
        setIsRecording(false);
        const handsDetected = feedback?.hands_detected || false;
        const pointingDetected = feedback?.pointing_detected || false;

        onComplete({
            gesture_joint_attention_score: pointingDetected ? 0 : (handsDetected ? 1 : 2),
            pointing_observed: pointingDetected
        });
    };

    return (
        <Card className="w-full max-w-4xl mx-auto border-2 border-orange-200">
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <Hand className="w-6 h-6 text-orange-500" />
                    Gestures & Multi-Modal Tracking
                    {isConnected ? (
                        <span className="text-xs bg-green-100 text-green-800 px-2 py-1 rounded flex items-center gap-1">
                            <Wifi className="w-3 h-3" /> Connected
                        </span>
                    ) : (
                        <span className="text-xs bg-red-100 text-red-800 px-2 py-1 rounded flex items-center gap-1">
                            <Wifi className="w-3 h-3" /> Disconnected
                        </span>
                    )}
                </CardTitle>
            </CardHeader>
            <CardContent className="space-y-6">
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    {/* Video Feed */}
                    <div className="md:col-span-2 aspect-video bg-black rounded-lg overflow-hidden relative border-2 border-gray-200 shadow-inner">
                        <video
                            ref={videoRef}
                            autoPlay
                            playsInline
                            muted
                            className="w-full h-full object-cover"
                        />
                        <canvas ref={canvasRef} className="hidden" />

                        {/* Live Status Overlay */}
                        {isRecording && feedback && (
                            <div className="absolute top-2 left-2 space-y-2">
                                {/* Gaze Status */}
                                <div className="bg-black/60 text-white px-3 py-1.5 rounded-lg text-sm backdrop-blur-sm flex items-center gap-2">
                                    <Eye className="w-4 h-4 text-blue-400" />
                                    <span>Gaze: <span className="font-bold text-blue-200">{feedback.gaze_direction?.toUpperCase() || "UNKNOWN"}</span></span>
                                </div>

                                {/* Gesture Status */}
                                <div className="bg-black/60 text-white px-3 py-1.5 rounded-lg text-sm backdrop-blur-sm flex items-center gap-2">
                                    <MousePointer2 className="w-4 h-4 text-orange-400" />
                                    <span>Pointing: <span className={`font-bold ${feedback.pointing_detected ? "text-green-400" : "text-gray-400"}`}>
                                        {feedback.pointing_detected ? "YES" : "NO"}
                                    </span></span>
                                </div>

                                {/* Movement Status */}
                                <div className="bg-black/60 text-white px-3 py-1.5 rounded-lg text-sm backdrop-blur-sm flex items-center gap-2">
                                    <Activity className="w-4 h-4 text-purple-400" />
                                    <span>Movement:
                                        {feedback.rocking_detected && <span className="ml-1 text-yellow-400 font-bold">ROCKING</span>}
                                        {feedback.hand_flapping_detected && <span className="ml-1 text-red-400 font-bold">FLAPPING</span>}
                                        {!feedback.rocking_detected && !feedback.hand_flapping_detected && <span className="ml-1 text-gray-400">Normal</span>}
                                    </span>
                                </div>
                            </div>
                        )}

                        {isRecording && (
                            <div className="absolute top-4 right-4 bg-red-500 text-white px-3 py-1 rounded-full animate-pulse font-mono">
                                {timeLeft}s
                            </div>
                        )}
                    </div>

                    {/* Instructions & Controls */}
                    <div className="space-y-4 flex flex-col justify-center bg-orange-50 p-4 rounded-lg border border-orange-100">
                        <h3 className="font-semibold text-orange-900">Instructions</h3>
                        <ul className="text-sm text-orange-800 space-y-2 list-disc list-inside">
                            <li>Ensure the child is visible in the camera.</li>
                            <li>Point to an object and ask the child to look.</li>
                            <li>Ask the child to point to something.</li>
                            <li>Observe for any repetitive movements.</li>
                        </ul>

                        <div className="pt-4">
                            {!isRecording ? (
                                <Button
                                    onClick={handleStart}
                                    disabled={!isConnected}
                                    className="w-full bg-orange-600 hover:bg-orange-700 text-white shadow-md"
                                >
                                    Start Test (20s)
                                </Button>
                            ) : (
                                <Button
                                    onClick={finishTest}
                                    variant="destructive"
                                    className="w-full shadow-md"
                                >
                                    Stop Test
                                </Button>
                            )}
                        </div>
                    </div>
                </div>
            </CardContent>
        </Card>
    );
};
