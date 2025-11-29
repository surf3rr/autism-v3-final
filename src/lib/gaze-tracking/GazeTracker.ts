import { FaceMesh, Results } from '@mediapipe/face_mesh';

export interface GazeData {
    gazeDirection: 'CENTER' | 'LEFT' | 'RIGHT' | 'BLINK';
    blinkDetected: boolean;
    leftEyeOpenness: number;
    rightEyeOpenness: number;
    headYaw: number;
    headPitch: number;
    headRoll: number;
}

export class GazeTracker {
    private faceMesh: FaceMesh;
    private lastGazeData: GazeData | null = null;

    private readonly LEFT_EYE = [33, 160, 158, 133, 153, 144];
    private readonly LEFT_IRIS = [468, 469, 470, 471, 472];

    private readonly RIGHT_EYE = [362, 385, 387, 263, 373, 380];
    private readonly RIGHT_IRIS = [473, 474, 475, 476, 477];

    private readonly BLINK_EAR_THRESHOLD = 0.25;
    private readonly HORIZONTAL_THRESHOLD = 0.12;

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

    private onResults(results: Results) {
        if (!results.multiFaceLandmarks || results.multiFaceLandmarks.length === 0) {
            this.lastGazeData = null;
            return;
        }

        const lm = results.multiFaceLandmarks[0];

        const leftEAR = this.calculateEAR(lm, this.LEFT_EYE);
        const rightEAR = this.calculateEAR(lm, this.RIGHT_EYE);
        const avgEAR = (leftEAR + rightEAR) / 2;
        const blinkDetected = avgEAR < this.BLINK_EAR_THRESHOLD;

        let gazeDirection: GazeData['gazeDirection'] = 'CENTER';

        if (blinkDetected) {
            gazeDirection = 'BLINK';
        } else {
            const leftOffset = this.getHorizontalNormalizedOffset(lm, this.LEFT_EYE, this.LEFT_IRIS);
            const rightOffset = this.getHorizontalNormalizedOffset(lm, this.RIGHT_EYE, this.RIGHT_IRIS);
            const avgOffset = (leftOffset + rightOffset) / 2;

            // FIXED LOGIC:
            // negative offset => user looking RIGHT
            // positive offset => user looking LEFT
            if (avgOffset < -this.HORIZONTAL_THRESHOLD) {
                gazeDirection = 'RIGHT';
            } else if (avgOffset > this.HORIZONTAL_THRESHOLD) {
                gazeDirection = 'LEFT';
            } else {
                gazeDirection = 'CENTER';
            }
        }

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

        this.lastGazeData = {
            gazeDirection,
            blinkDetected,
            leftEyeOpenness: leftEAR,
            rightEyeOpenness: rightEAR,
            headYaw: yaw,
            headPitch: pitch,
            headRoll: roll,
        };
    }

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
