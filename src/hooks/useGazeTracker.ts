import { useRef, useState, useCallback, useEffect } from 'react';
import { GazeTrackerML, GazeData, AutismGazeAnalysis } from '../lib/gaze-tracking/GazeTrackerML';

export const useGazeTrackerML = () => {
    const videoRef = useRef<HTMLVideoElement>(null);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const gazeTrackerRef = useRef<GazeTrackerML | null>(null);
    const animationFrameRef = useRef<number | null>(null); // Fixed: added null type
    const isTrackingRef = useRef(false);

    const [gazeData, setGazeData] = useState<GazeData | null>(null);
    const [analysis, setAnalysis] = useState<AutismGazeAnalysis | null>(null);
    const [isInitialized, setIsInitialized] = useState(false);
    const [isTracking, setIsTracking] = useState(false);

    const initializeTracker = useCallback(() => {
        if (gazeTrackerRef.current) return;

        const tracker = new GazeTrackerML();
        tracker.setAnalysisCallback((newAnalysis: AutismGazeAnalysis) => {
            setAnalysis(newAnalysis);
        });

        gazeTrackerRef.current = tracker;
    }, []);

    const startTracking = useCallback(async () => {
        if (!gazeTrackerRef.current || !videoRef.current) return;

        try {
            gazeTrackerRef.current.resetAnalysis();
            setAnalysis(null);

            const stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: 640,
                    height: 480,
                    frameRate: { ideal: 30 }
                }
            });

            videoRef.current.srcObject = stream;
            setIsTracking(true);
            setIsInitialized(true);
            isTrackingRef.current = true;

            const processFrame = async () => {
                if (!gazeTrackerRef.current || !videoRef.current || !isTrackingRef.current) {
                    return;
                }

                try {
                    await gazeTrackerRef.current.send(videoRef.current);
                    setGazeData(gazeTrackerRef.current.getGazeData());
                } catch (error) {
                    console.error('Error processing frame:', error);
                }

                if (isTrackingRef.current) {
                    animationFrameRef.current = requestAnimationFrame(processFrame);
                }
            };

            // Clear any existing animation frame
            if (animationFrameRef.current) {
                cancelAnimationFrame(animationFrameRef.current);
            }
            animationFrameRef.current = requestAnimationFrame(processFrame);

        } catch (error) {
            console.error('Error starting camera:', error);
            setIsTracking(false);
            isTrackingRef.current = false;
        }
    }, []);

    const stopTracking = useCallback(() => {
        setIsTracking(false);
        isTrackingRef.current = false;

        if (animationFrameRef.current !== null) {
            cancelAnimationFrame(animationFrameRef.current);
            animationFrameRef.current = null;
        }

        if (videoRef.current?.srcObject) {
            const stream = videoRef.current.srcObject as MediaStream;
            stream.getTracks().forEach(track => track.stop());
            videoRef.current.srcObject = null;
        }
    }, []);

    const getCurrentAnalysis = useCallback((): AutismGazeAnalysis | null => {
        return gazeTrackerRef.current?.getAutismAnalysis() || null;
    }, []);

    useEffect(() => {
        initializeTracker();

        return () => {
            stopTracking();
        };
    }, [initializeTracker, stopTracking]);

    return {
        videoRef,
        canvasRef,
        gazeData,
        analysis,
        isInitialized,
        isTracking,
        startTracking,
        stopTracking,
        getCurrentAnalysis
    };
};