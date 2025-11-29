import React, { useEffect, useRef, useState } from 'react';
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { Ear, Mic, Wifi, User, Brain, RotateCcw } from 'lucide-react';

interface NameResponseData {
    response_to_name_score: 0 | 1 | 2;
    response_latency_ms: number | null;
    total_name_calls: number;
    successful_responses: number;
    response_rate: number;
    average_latency: number;
    ml_confidence: number;
}

interface NameResponseModuleProps {
    onComplete: (data: NameResponseData) => void;
}

interface HeadTurnEvent {
    timestamp: number;
    direction: 'left' | 'right' | 'towards' | 'away';
    confidence: number;
    latency?: number;
}

export const NameResponseModuleML: React.FC<NameResponseModuleProps> = ({ onComplete }) => {
    const videoRef = useRef<HTMLVideoElement>(null);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const wsRef = useRef<WebSocket | null>(null);
    const audioContextRef = useRef<AudioContext | null>(null);
    const recognitionRef = useRef<any>(null);

    const [stream, setStream] = useState<MediaStream | null>(null);
    const [isRecording, setIsRecording] = useState(false);
    const [timeLeft, setTimeLeft] = useState(30);
    const [status, setStatus] = useState("Ready to start name response test");
    const [isConnected, setIsConnected] = useState(false);
    const [feedback, setFeedback] = useState<any>(null);
    const [childName, setChildName] = useState("");
    const [isListening, setIsListening] = useState(false);
    const [showNameInput, setShowNameInput] = useState(true);

    // ML Analysis State
    const [nameCallCount, setNameCallCount] = useState(0);
    const [headTurnCount, setHeadTurnCount] = useState(0);
    const [headTurnEvents, setHeadTurnEvents] = useState<HeadTurnEvent[]>([]);
    const [lastNameCallTime, setLastNameCallTime] = useState<number | null>(null);
    const [responseRate, setResponseRate] = useState(0);
    const [averageLatency, setAverageLatency] = useState<number>(0);

    // Initialize components
    useEffect(() => {
        startCamera();
        connectWebSocket();
        initializeSpeechRecognition();
        return () => {
            stopCamera();
            if (wsRef.current) wsRef.current.close();
            if (audioContextRef.current) {
                audioContextRef.current.close();
            }
            if (recognitionRef.current) {
                recognitionRef.current.stop();
            }
        };
    }, []);

    // Real-time frame processing with ML
    useEffect(() => {
        let interval: NodeJS.Timeout;
        let frameId: number;

        if (isRecording && timeLeft > 0 && isConnected) {
            // Countdown timer
            interval = setInterval(() => {
                setTimeLeft((prev) => prev - 1);
            }, 1000);

            // ML Frame processing loop
            const processFrame = () => {
                if (videoRef.current && canvasRef.current && wsRef.current?.readyState === WebSocket.OPEN) {
                    const video = videoRef.current;
                    const canvas = canvasRef.current;
                    const ctx = canvas.getContext('2d');

                    if (ctx && video.readyState === 4 && video.videoWidth > 0) {
                        // Capture frame
                        canvas.width = video.videoWidth;
                        canvas.height = video.videoHeight;
                        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

                        // Send to ML backend for head pose analysis
                        const imageData = canvas.toDataURL('image/jpeg', 0.8);
                        wsRef.current.send(JSON.stringify({
                            task: "name_response_ml",
                            image: imageData,
                            timestamp: Date.now(),
                            name_call_active: lastNameCallTime !== null && (Date.now() - lastNameCallTime < 3000)
                        }));
                    }
                }
                frameId = requestAnimationFrame(processFrame);
            };
            processFrame();

        } else if (timeLeft === 0 && isRecording) {
            finishTest();
        }

        return () => {
            clearInterval(interval);
            cancelAnimationFrame(frameId);
        };
    }, [isRecording, timeLeft, isConnected, lastNameCallTime]);

    const connectWebSocket = () => {
        const wsUrl = import.meta.env.VITE_WS_URL || 'ws://localhost:8000';
        // Close existing connection if any
        if (wsRef.current) {
            wsRef.current.close();
        }

        console.log(`Attempting to connect to ${wsUrl}/ws/analyze_ml`);
        const ws = new WebSocket(`${wsUrl}/ws/analyze_ml`);

        ws.onopen = () => {
            console.log('Connected to ML Analysis Backend');
            setIsConnected(true);
            setStatus("ML Backend Connected");
        };

        ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                setFeedback(data);

                // Process ML head turn detection
                if (data.head_turn_detected && data.turn_confidence > 0.7) {
                    handleHeadTurnDetection(data);
                }

            } catch (error) {
                console.error('Error parsing WebSocket message:', error);
            }
        };

        ws.onclose = (event) => {
            console.log('Disconnected from ML Backend', event.code, event.reason);
            setIsConnected(false);

            // Attempt reconnection after 3 seconds
            setTimeout(() => {
                if (isRecording || !isConnected) {
                    console.log("Reconnecting...");
                    connectWebSocket();
                }
            }, 3000);
        };

        ws.onerror = (error) => {
            console.error('WebSocket error:', error);
            setIsConnected(false);
        };

        wsRef.current = ws;
    };

    const initializeSpeechRecognition = () => {
        const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;

        if (!SpeechRecognition) {
            console.error('Speech recognition not supported');
            setStatus("⚠ Speech recognition not supported in this browser. Please use Chrome or Edge.");
            return;
        }

        const recognition = new SpeechRecognition();
        recognition.continuous = true;
        recognition.interimResults = true;
        recognition.lang = 'en-US';

        recognition.onresult = (event: any) => {
            const transcript = Array.from(event.results)
                .map((result: any) => result[0].transcript)
                .join('')
                .toLowerCase();

            console.log("Speech detected:", transcript); // Debug log

            // Check if the child's name was spoken
            if (childName && transcript.includes(childName.trim().toLowerCase())) {
                console.log("Name match detected!");
                handleNameDetected();
            }
        };

        recognition.onerror = (event: any) => {
            console.error('Speech recognition error:', event.error);
            if (event.error === 'no-speech') {
                // Restart recognition if it stops due to no speech
                if (isRecording) {
                    setTimeout(() => {
                        try {
                            recognition.start();
                        } catch (e) {
                            // Already started
                        }
                    }, 100);
                }
            }
        };

        recognition.onend = () => {
            // Auto-restart if still recording
            if (isRecording) {
                try {
                    recognition.start();
                    setIsListening(true);
                } catch (e) {
                    console.log('Recognition already started');
                }
            } else {
                setIsListening(false);
            }
        };

        recognitionRef.current = recognition;
    };

    const handleNameDetected = () => {
        if (!isRecording) return;

        const now = Date.now();
        setNameCallCount(prev => {
            const newCount = prev + 1;

            // Update response rate
            const newResponseRate = headTurnCount / newCount;
            setResponseRate(newResponseRate);

            return newCount;
        });

        setLastNameCallTime(now);
        setStatus(`🎯 "${childName}" detected! Watching for response...`);

        // Visual feedback
        if (videoRef.current) {
            videoRef.current.style.boxShadow = '0 0 20px green';
            setTimeout(() => {
                if (videoRef.current) {
                    videoRef.current.style.boxShadow = '';
                }
            }, 500);
        }

        // Play audio feedback
        playBeep();
    };

    const startCamera = async () => {
        try {
            const mediaStream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: 640,
                    height: 480,
                    frameRate: { ideal: 30 }
                },
                audio: true
            });
            setStream(mediaStream);
            if (videoRef.current) {
                videoRef.current.srcObject = mediaStream;
            }
        } catch (err) {
            console.error("Error accessing media:", err);
            setStatus("Error: Cannot access camera/microphone");
        }
    };

    const stopCamera = () => {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            setStream(null);
        }
    };

    const handleHeadTurnDetection = (mlData: any) => {
        const now = Date.now();
        const newHeadTurn: HeadTurnEvent = {
            timestamp: now,
            direction: mlData.turn_direction,
            confidence: mlData.turn_confidence
        };

        // Calculate latency if we have a recent name call
        if (lastNameCallTime && (now - lastNameCallTime < 3000)) {
            const latency = now - lastNameCallTime;
            newHeadTurn.latency = latency;

            setHeadTurnCount(prev => {
                const newCount = prev + 1;

                // Update average latency
                setAverageLatency(prevAvg => {
                    if (prevAvg === 0) return latency;
                    return (prevAvg * prev + latency) / newCount;
                });

                return newCount;
            });

            setStatus(`✅ Response detected! Latency: ${latency}ms`);

            // Reset name call tracking after successful response
            setTimeout(() => {
                setLastNameCallTime(null);
                setStatus(`Listening for "${childName}"...`);
            }, 1000);
        }

        setHeadTurnEvents(prev => [...prev, newHeadTurn]);
    };

    const playBeep = () => {
        if (!audioContextRef.current) {
            audioContextRef.current = new AudioContext();
        }

        const ctx = audioContextRef.current;
        const oscillator = ctx.createOscillator();
        const gainNode = ctx.createGain();

        oscillator.connect(gainNode);
        gainNode.connect(ctx.destination);

        oscillator.frequency.value = 800;
        oscillator.type = 'sine';

        gainNode.gain.setValueAtTime(0.3, ctx.currentTime);
        gainNode.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.1);

        oscillator.start(ctx.currentTime);
        oscillator.stop(ctx.currentTime + 0.1);
    };

    const handleStart = () => {
        if (!childName.trim()) {
            setStatus("Please enter the child's name first!");
            return;
        }

        setShowNameInput(false);

        // Reset all counters
        setNameCallCount(0);
        setHeadTurnCount(0);
        setHeadTurnEvents([]);
        setLastNameCallTime(null);
        setResponseRate(0);
        setAverageLatency(0);

        setIsRecording(true);
        setTimeLeft(30);
        setStatus(`Test started - Say "${childName}" out loud to trigger detection`);

        // Start speech recognition
        if (recognitionRef.current) {
            try {
                recognitionRef.current.start();
                setIsListening(true);
            } catch (e) {
                console.log('Speech recognition already started');
            }
        }
    };

    const stopTest = () => {
        setIsRecording(false);
        setIsListening(false);
        if (recognitionRef.current) {
            recognitionRef.current.stop();
        }
        setShowNameInput(true);
    };

    const finishTest = () => {
        stopTest();
        setLastNameCallTime(null);

        // Calculate final metrics
        const finalResponseRate = nameCallCount > 0 ? (headTurnCount / nameCallCount) : 0;

        // ML-powered scoring
        const mlScore = calculateMLScore(finalResponseRate, averageLatency, headTurnEvents);

        onComplete({
            response_to_name_score: mlScore,
            response_latency_ms: averageLatency > 0 ? Math.round(averageLatency) : null,
            total_name_calls: nameCallCount,
            successful_responses: headTurnCount,
            response_rate: Math.round(finalResponseRate * 100),
            average_latency: Math.round(averageLatency),
            ml_confidence: calculateMLConfidence(headTurnEvents)
        });
    };

    const calculateMLScore = (responseRate: number, avgLatency: number, events: HeadTurnEvent[]): 0 | 1 | 2 => {
        // ML-based scoring considering multiple factors
        let score: 0 | 1 | 2 = 2; // Start with high risk

        if (responseRate >= 0.8 && avgLatency < 1500) {
            score = 0; // Low risk - quick, consistent responses
        } else if (responseRate >= 0.5 && avgLatency < 2500) {
            score = 1; // Medium risk - some delays or inconsistent
        }

        // Adjust based on ML confidence and pattern consistency
        const highConfidenceTurns = events.filter(e => e.confidence > 0.8).length;
        if (highConfidenceTurns >= 3 && responseRate >= 0.6) {
            // Safe type conversion - ensure we stay within 0-2 range
            const adjustedScore = Math.max(0, score - 1);
            score = adjustedScore as 0 | 1 | 2;
        }

        return score;
    };

    const calculateMLConfidence = (events: HeadTurnEvent[]): number => {
        if (events.length === 0) return 0.5; // Default confidence

        const avgConfidence = events.reduce((sum, event) => sum + event.confidence, 0) / events.length;
        const consistency = Math.min(events.length / 5, 1); // More events = more confidence

        return Math.round((avgConfidence * 0.7 + consistency * 0.3) * 100);
    };

    return (
        <Card className="w-full max-w-4xl mx-auto border-2 border-purple-200">
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <Brain className="w-6 h-6 text-purple-500" />
                    Voice-Activated ML Name Response
                    {isConnected ? (
                        <span className="text-xs bg-green-100 text-green-800 px-2 py-1 rounded flex items-center gap-1">
                            <Wifi className="w-3 h-3" /> ML Connected
                        </span>
                    ) : (
                        <span className="text-xs bg-red-100 text-red-800 px-2 py-1 rounded flex items-center gap-1">
                            <Wifi className="w-3 h-3" /> Disconnected
                        </span>
                    )}
                </CardTitle>
            </CardHeader>
            <CardContent className="space-y-6">
                {/* Real-time Stats Dashboard */}
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4 p-4 bg-purple-50 rounded-lg">
                    <div className="text-center">
                        <div className="text-2xl font-bold text-purple-600">{nameCallCount}</div>
                        <div className="text-xs text-gray-600">Name Calls</div>
                    </div>
                    <div className="text-center">
                        <div className="text-2xl font-bold text-green-600">{headTurnCount}</div>
                        <div className="text-xs text-gray-600">Responses</div>
                    </div>
                    <div className="text-center">
                        <div className="text-2xl font-bold text-blue-600">
                            {responseRate > 0 ? Math.round(responseRate * 100) : 0}%
                        </div>
                        <div className="text-xs text-gray-600">Response Rate</div>
                    </div>
                    <div className="text-center">
                        <div className="text-2xl font-bold text-orange-600">
                            {averageLatency > 0 ? Math.round(averageLatency) : '--'}ms
                        </div>
                        <div className="text-xs text-gray-600">Avg Latency</div>
                    </div>
                </div>

                {/* Name Input Section */}
                {showNameInput && (
                    <div className="p-4 bg-gradient-to-r from-purple-100 to-pink-100 rounded-lg border-2 border-purple-300">
                        <label className="block text-sm font-semibold text-purple-900 mb-2">
                            Enter Child's Name:
                        </label>
                        <input
                            type="text"
                            value={childName}
                            onChange={(e) => setChildName(e.target.value)}
                            placeholder="e.g., Emma, Liam, Ava, etc."
                            className="w-full px-4 py-2 border-2 border-purple-300 rounded-lg focus:outline-none focus:border-purple-500"
                            disabled={isRecording}
                        />
                        <p className="text-xs text-purple-700 mt-2">
                            ℹ The system will automatically detect when you say this name out loud
                        </p>
                    </div>
                )}

                {/* Camera View */}
                <div className="relative aspect-video bg-black rounded-lg overflow-hidden border-2 border-purple-200">
                    <video
                        ref={videoRef}
                        autoPlay
                        playsInline
                        muted
                        className="w-full h-full object-cover"
                    />
                    <canvas
                        ref={canvasRef}
                        className="hidden"
                    />

                    {/* Overlay Status */}
                    <div className="absolute top-4 left-4 right-4 flex justify-between items-start">
                        <div className="bg-black/50 text-white px-3 py-1 rounded-full text-sm backdrop-blur-sm">
                            {status}
                        </div>
                        <div className={`px-3 py-1 rounded-full text-sm backdrop-blur-sm ${isRecording ? 'bg-red-500/80 text-white animate-pulse' : 'bg-gray-500/50 text-white'
                            }`}>
                            {isRecording ? `Recording: ${timeLeft}s` : 'Standby'}
                        </div>
                    </div>

                    {/* ML Feedback Overlay */}
                    {feedback && isRecording && (
                        <div className="absolute bottom-4 left-4 bg-black/50 text-white p-2 rounded text-xs backdrop-blur-sm">
                            <div>Head Pose: {feedback.head_pose}</div>
                            <div>Confidence: {Math.round(feedback.turn_confidence * 100)}%</div>
                        </div>
                    )}
                </div>

                {/* Controls */}
                <div className="flex gap-4 justify-center">
                    {!isRecording ? (
                        <Button
                            onClick={handleStart}
                            className={`px-8 py-6 text-lg rounded-xl shadow-lg hover:shadow-xl transition-all ${!isConnected ? 'bg-gray-400' :
                                    !childName.trim() ? 'bg-purple-300' :
                                        'bg-purple-600 hover:bg-purple-700'
                                } text-white`}
                            disabled={!isConnected}
                        >
                            <Mic className="w-6 h-6 mr-2" />
                            {!isConnected ? 'Connecting to AI...' : 'Start Test'}
                        </Button>
                    ) : (
                        <Button
                            onClick={finishTest}
                            variant="destructive"
                            className="px-8 py-6 text-lg rounded-xl shadow-lg hover:shadow-xl transition-all"
                        >
                            Stop Test
                        </Button>
                    )}
                </div>

                {/* Progress Bar */}
                {isRecording && (
                    <div className="space-y-2">
                        <div className="flex justify-between text-xs text-gray-500">
                            <span>Progress</span>
                            <span>{Math.round(((30 - timeLeft) / 30) * 100)}%</span>
                        </div>
                        <Progress value={((30 - timeLeft) / 30) * 100} className="h-2" />
                    </div>
                )}
            </CardContent>
        </Card>
    );
};