const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const startCameraBtn = document.getElementById("startCameraBtn");
const detectBtn = document.getElementById("detectBtn");
const emotionResult = document.getElementById("emotionResult");
const emotionInput = document.getElementById("emotionInput");
const moodButtons = document.querySelectorAll(".mood-btn");
const modelStatus = document.getElementById("modelStatus");

let stream;
let advancedModelReady = false;
let faceApiLoadAttempted = false;

function clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
}

function averageList(values) {
    if (!values || values.length === 0) return 0;
    return Number((values.reduce((sum, val) => sum + val, 0) / values.length).toFixed(1));
}

function voteCounts(votes) {
    const counts = { Happy: 0, Sad: 0, Angry: 0, Neutral: 0 };
    votes.forEach((vote) => {
        if (counts[vote] !== undefined) counts[vote] += 1;
    });
    return counts;
}

function normalizeScores(scores) {
    const total = Object.values(scores).reduce((sum, val) => sum + val, 0);
    if (!total) return { Happy: 0, Sad: 0, Angry: 0, Neutral: 0 };
    return {
        Happy: Number(((scores.Happy * 100) / total).toFixed(1)),
        Sad: Number(((scores.Sad * 100) / total).toFixed(1)),
        Angry: Number(((scores.Angry * 100) / total).toFixed(1)),
        Neutral: Number(((scores.Neutral * 100) / total).toFixed(1)),
    };
}

function chooseFinalEmotion(fusedScores, counts) {
    const topScoreLabel = Object.keys(fusedScores).reduce((best, current) =>
        fusedScores[current] > fusedScores[best] ? current : best
    );
    const topVoteLabel = Object.keys(counts).reduce((best, current) =>
        counts[current] > counts[best] ? current : best
    );
    if (topScoreLabel === "Neutral") {
        const nonNeutralBest = ["Happy", "Sad", "Angry"].reduce((best, current) =>
            fusedScores[current] > fusedScores[best] ? current : best
        );
        if (fusedScores[nonNeutralBest] >= 30 && fusedScores.Neutral - fusedScores[nonNeutralBest] <= 6) {
            return nonNeutralBest;
        }
    }
    if (Math.abs((fusedScores[topScoreLabel] || 0) - (fusedScores[topVoteLabel] || 0)) <= 2.5 && topVoteLabel !== "Neutral") {
        return topVoteLabel;
    }
    return topScoreLabel;
}

function mapExpressionsToAppScores(expressions) {
    const happy = Number(expressions.happy || 0) * 100;
    const sad = (Number(expressions.sad || 0) + Number(expressions.fearful || 0) * 0.45) * 100;
    const angry = (Number(expressions.angry || 0) + Number(expressions.disgusted || 0) * 0.55) * 100;
    const neutral = (Number(expressions.neutral || 0) + Number(expressions.surprised || 0) * 0.35) * 100;
    return normalizeScores({ Happy: happy, Sad: sad, Angry: angry, Neutral: neutral });
}

function highlightMood(mood) {
    moodButtons.forEach((button) => {
        button.classList.toggle("active", button.dataset.mood === mood);
    });
}

async function loadAdvancedModel() {
    if (advancedModelReady || faceApiLoadAttempted) return;
    faceApiLoadAttempted = true;
    if (!window.faceapi) {
        if (modelStatus) modelStatus.textContent = "Advanced model unavailable, using server detector.";
        return;
    }
    try {
        const modelUri = "https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/";
        await window.faceapi.nets.tinyFaceDetector.loadFromUri(modelUri);
        await window.faceapi.nets.faceExpressionNet.loadFromUri(modelUri);
        advancedModelReady = true;
        if (modelStatus) modelStatus.textContent = "Advanced model ready (browser detector active).";
    } catch (_error) {
        advancedModelReady = false;
        if (modelStatus) modelStatus.textContent = "Advanced model failed to load, using server detector.";
    }
}

async function startCamera() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        video.srcObject = stream;
        await loadAdvancedModel();
    } catch (_error) {
        emotionResult.textContent = "Emotion: Camera access denied. Server mode will be used.";
    }
}

async function detectEmotionWithAdvancedModel() {
    const votes = [];
    const totals = { Happy: 0, Sad: 0, Angry: 0, Neutral: 0 };
    const confidenceValues = [];
    const qualityValues = [];

    for (let i = 0; i < 18; i += 1) {
        const detection = await window.faceapi
            .detectSingleFace(video, new window.faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.45 }))
            .withFaceExpressions();
        if (detection && detection.expressions) {
            const scores = mapExpressionsToAppScores(detection.expressions);
            const label = Object.keys(scores).reduce((best, current) =>
                scores[current] > scores[best] ? current : best
            );
            const sorted = Object.values(scores).sort((a, b) => b - a);
            const margin = (sorted[0] || 0) - (sorted[1] || 0);
            const box = detection.detection?.box || { width: 1, height: 1 };
            const faceRatio = (box.width * box.height) / (video.videoWidth * video.videoHeight || 1);
            const quality = clamp(faceRatio * 700, 0, 100);

            votes.push(label);
            confidenceValues.push(margin);
            qualityValues.push(quality);
            totals.Happy += scores.Happy;
            totals.Sad += scores.Sad;
            totals.Angry += scores.Angry;
            totals.Neutral += scores.Neutral;
        }
        await new Promise((resolve) => setTimeout(resolve, 130));
    }

    if (votes.length < 5) {
        return { ok: false };
    }

    const fused = normalizeScores(totals);
    let finalEmotion = chooseFinalEmotion(fused, voteCounts(votes));
    const avgConfidence = averageList(confidenceValues);
    const avgQuality = averageList(qualityValues);
    const lowConfidence = avgConfidence < 12 || avgQuality < 24;
    if (lowConfidence) finalEmotion = "Neutral";

    return { ok: true, emotion: finalEmotion, lowConfidence };
}

async function detectEmotion() {
    detectBtn.disabled = true;
    emotionResult.textContent = "Emotion: Scanning...";

    if (!video.srcObject) {
        const response = await fetch("/api/detect-emotion", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ mode: "server" }),
        });
        const data = await response.json();
        emotionResult.textContent = `Emotion: ${data.emotion}${data.note ? ` (${data.note})` : ""}`;
        emotionInput.value = data.emotion;
        highlightMood(data.emotion);
        detectBtn.disabled = false;
        return;
    }

    if (advancedModelReady) {
        const advanced = await detectEmotionWithAdvancedModel();
        if (advanced.ok) {
            const note = advanced.lowConfidence ? " (low confidence, choose manually if needed)" : "";
            emotionResult.textContent = `Emotion: ${advanced.emotion}${note}`;
            emotionInput.value = advanced.emotion;
            highlightMood(advanced.emotion);
            detectBtn.disabled = false;
            return;
        }
    }

    const ctx = canvas.getContext("2d");
    const votes = [];
    for (let i = 0; i < 12; i += 1) {
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const response = await fetch("/api/detect-emotion", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ mode: "frame", frame: canvas.toDataURL("image/jpeg") }),
        });
        const data = await response.json();
        if (!data.error && data.emotion) votes.push(data.emotion);
        await new Promise((resolve) => setTimeout(resolve, 180));
    }

    if (votes.length === 0) {
        emotionResult.textContent = "Emotion: Face not detected clearly. Move closer and keep full face in frame.";
        detectBtn.disabled = false;
        return;
    }
    const counts = voteCounts(votes);
    const finalEmotion = Object.keys(counts).reduce((best, current) =>
        counts[current] > counts[best] ? current : best
    );
    emotionResult.textContent = `Emotion: ${finalEmotion}`;
    emotionInput.value = finalEmotion;
    highlightMood(finalEmotion);
    detectBtn.disabled = false;
}

if (startCameraBtn) startCameraBtn.addEventListener("click", startCamera);
if (detectBtn) detectBtn.addEventListener("click", detectEmotion);

moodButtons.forEach((button) => {
    button.addEventListener("click", () => {
        const mood = button.dataset.mood;
        emotionInput.value = mood;
        emotionResult.textContent = `Emotion: ${mood} (manual selection)`;
        highlightMood(mood);
    });
});
