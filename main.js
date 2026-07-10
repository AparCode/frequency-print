const uploadInput = document.getElementById('audio');
const audioPlayer = document.getElementById('audioPlayer');
const predictBtn = document.getElementById('predictBtn');
const clearBtn = document.getElementById('clearBtn');
const backendStatus = document.getElementById('backendStatus');
const deviceName = document.getElementById('deviceName');
const modelName = document.getElementById('modelName');
const fileName = document.getElementById('fileName');
const fileMeta = document.getElementById('fileMeta');
const predictionStatus = document.getElementById('predictionStatus');
const predictionResult = document.getElementById('predictionResult');
const confidenceValue = document.getElementById('confidenceValue');
const thresholdValue = document.getElementById('thresholdValue');
const checkpointValue = document.getElementById('checkpointValue');

let currentObjectUrl = null;
let selectedAudioFile = null;

function resolveApiBase() {
    const queryApi = new URLSearchParams(window.location.search).get('api');
    const storedApi = window.localStorage.getItem('FP_API_BASE');
    const globalApi = window.FP_API_BASE;

    if (queryApi) {
        window.localStorage.setItem('FP_API_BASE', queryApi);
    }

    const base = queryApi || globalApi || storedApi || '';
    return base.replace(/\/+$/, '');
}

const API_BASE = resolveApiBase();

function buildApiUrl(path) {
    return `${API_BASE}${path}`;
}

function getSelectedAudioFile() {
    return selectedAudioFile;
}

function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) {
        return '0 B';
    }

    const units = ['B', 'KB', 'MB', 'GB'];
    const unitIndex = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
    const value = bytes / Math.pow(1024, unitIndex);
    return value.toFixed(value >= 10 || unitIndex === 0 ? 0 : 1) + ' ' + units[unitIndex];
}

function setBackendState(text, isReady) {
    backendStatus.textContent = text;
    backendStatus.className = isReady ? 'status-pill status-ready' : 'status-pill status-waiting';
    predictBtn.disabled = !isReady;
}

function clearSelection() {
    selectedAudioFile = null;
    uploadInput.value = '';

    if (currentObjectUrl) {
        URL.revokeObjectURL(currentObjectUrl);
        currentObjectUrl = null;
    }

    audioPlayer.removeAttribute('src');
    audioPlayer.load();
    fileName.textContent = 'No file selected';
    fileMeta.textContent = 'Select a file to see details here';
    predictionStatus.textContent = 'Upload a file to begin.';
    predictionResult.textContent = 'Waiting for analysis';
    confidenceValue.textContent = '--';
    thresholdValue.textContent = '--';
    checkpointValue.textContent = '--';
}

async function getSelectedAudioBytes() {
    if (!selectedAudioFile) {
        return null;
    }

    return await selectedAudioFile.arrayBuffer();
}

async function sendToBackEnd(file) {
    const data = new FormData();
    data.append('audio', file);
    const response = await fetch(buildApiUrl('/predict'), {
        method: "POST",
        body: data
    });

    if (!response.ok) {
        throw new Error('Prediction request failed');
    }

    return await response.json();
}

window.getSelectedAudioFile = getSelectedAudioFile;
window.getSelectedAudioBytes = getSelectedAudioBytes;

async function loadBackendInfo() {
    try {
        const response = await fetch(buildApiUrl('/health'));
        const data = await response.json();

        if (!response.ok || !data.ok) {
            setBackendState('Loading model...', false);
            modelName.textContent = data.model || 'Loading...';
            deviceName.textContent = data.device || 'CPU';
            return;
        }

        setBackendState('Ready', true);
        modelName.textContent = data.model || 'Unknown';
        deviceName.textContent = data.device || 'CPU';
        thresholdValue.textContent = Number(data.threshold ?? 0.5).toFixed(2);
        checkpointValue.textContent = data.checkpoint ? data.checkpoint.split(/[/\\]/).pop() : '--';
    } catch (error) {
        setBackendState('Unavailable', false);
        modelName.textContent = 'Unknown';
        deviceName.textContent = 'Unknown';
        predictionStatus.textContent = API_BASE
            ? 'Backend check failed: ' + error.message
            : 'Backend not configured for static hosting. Add ?api=https://your-backend-url';
    }
}

uploadInput.addEventListener('change', function(event) {
    const file = event.target.files[0];
    if (file) {
        selectedAudioFile = file;

        if (currentObjectUrl) {
            URL.revokeObjectURL(currentObjectUrl);
        }

        const url = URL.createObjectURL(file);
        currentObjectUrl = url;
        audioPlayer.src = url;
        audioPlayer.load();

        fileName.textContent = file.name;
        fileMeta.textContent = [file.type || 'audio file', formatBytes(file.size)].join(' • ');
        predictionStatus.textContent = 'File loaded. Preview it, then run the prediction.';
        predictionResult.textContent = 'Waiting for analysis';
        confidenceValue.textContent = '--';
        thresholdValue.textContent = thresholdValue.textContent === '--' ? '--' : thresholdValue.textContent;
        checkpointValue.textContent = checkpointValue.textContent === '--' ? '--' : checkpointValue.textContent;
    }
});

clearBtn.addEventListener('click', clearSelection);

predictBtn.addEventListener('click', async function() {
    const file = getSelectedAudioFile();
    if (!file) {
        predictionStatus.textContent = 'Choose an audio file before running a prediction.';
        return;
    }

    predictBtn.disabled = true;
    predictionStatus.textContent = 'Analyzing audio...';
    predictionResult.textContent = 'Working...';

    try {
        const data = await sendToBackEnd(file);
        const label = data.label || data.prediction || 'unknown';
        const hasConfidence = data.confidence !== undefined && data.confidence !== null;
        const confidence = hasConfidence ? (Number(data.confidence) * 100).toFixed(2) + '%' : '--';
        const threshold = data.threshold !== undefined && data.threshold !== null
            ? Number(data.threshold).toFixed(2)
            : thresholdValue.textContent || '--';
        const checkpoint = data.checkpoint ? data.checkpoint.split(/[/\\]/).pop() : checkpointValue.textContent || '--';

        predictionResult.textContent = label.toUpperCase();
        predictionResult.className = label === 'real' ? 'result-value result-real' : 'result-value result-fake';
        confidenceValue.textContent = confidence;
        thresholdValue.textContent = threshold;
        checkpointValue.textContent = checkpoint;
        predictionStatus.textContent = 'Prediction complete.';
    } catch (error) {
        predictionStatus.textContent = 'Prediction failed: ' + error.message;
        predictionResult.textContent = 'Error';
        predictionResult.className = 'result-value result-error';
    } finally {
        predictBtn.disabled = false;
    }
});

loadBackendInfo();