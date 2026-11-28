const separateLocalFrontend = ['127.0.0.1', 'localhost'].includes(window.location.hostname)
    && ['5500', '3000'].includes(window.location.port);
const API_URL = separateLocalFrontend ? 'http://127.0.0.1:8000/predict' : '/api/predict';

const dropZone = document.getElementById('dropZone');
const imageInput = document.getElementById('imageInput');
const previewContainer = document.getElementById('previewContainer');
const imagePreview = document.getElementById('imagePreview');
const removeImgBtn = document.getElementById('removeImgBtn');
const analyzeBtn = document.getElementById('analyzeBtn');
const cropSelect = document.getElementById('cropSelect');
const badgeStatus = document.getElementById('badgeStatus');
const resultIcon = document.getElementById('resultIcon');
const resultHelp = document.getElementById('resultHelp');
const modelInfo = document.getElementById('modelInfo');
const evaluationPanel = document.getElementById('modelEvaluation');

const potatoStates = {
    sin_signos_claros: { tone: 'clear', icon: 'fa-circle-check', help: 'El modelo no encontró signos claros de tizón en esta foto.' },
    signos_compatibles: { tone: 'warning', icon: 'fa-triangle-exclamation', help: 'La hoja presenta rasgos visuales compatibles con tizón.' },
    no_concluyente: { tone: 'uncertain', icon: 'fa-circle-question', help: 'Sube otra foto de una sola hoja de papa, bien iluminada y enfocada.' },
};

const initialState = document.getElementById('initialState');
const loadingState = document.getElementById('loadingState');
const resultContent = document.getElementById('resultContent');

const cropName = document.getElementById('cropName');
const conditionName = document.getElementById('conditionName');
const confidenceBar = document.getElementById('confidenceBar');
const confidenceText = document.getElementById('confidenceText');
const topPredictionsList = document.getElementById('topPredictionsList');

let selectedFile = null;

cropSelect.addEventListener('change', resetResults);

// Manejo de eventos de selección de archivo
imageInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelect(e.target.files[0]);
    }
});

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length > 0) {
        handleFileSelect(e.dataTransfer.files[0]);
    }
});

function handleFileSelect(file) {
    if (!file.type.startsWith('image/')) {
        alert('Por favor selecciona una imagen válida.');
        return;
    }
    selectedFile = file;
    resetResults();
    const reader = new FileReader();
    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        dropZone.classList.add('hidden');
        previewContainer.classList.remove('hidden');
        analyzeBtn.disabled = false;
    };
    reader.readAsDataURL(file);
}

removeImgBtn.addEventListener('click', () => {
    selectedFile = null;
    imageInput.value = '';
    previewContainer.classList.add('hidden');
    dropZone.classList.remove('hidden');
    analyzeBtn.disabled = true;
    resetResults();
});

// Diccionario completo de traducción para las 23 clases en español
const translations = {
    // Cultivos
    "Apple": "Manzano",
    "Corn (maize)": "Maíz",
    "Corn_(maize)": "Maíz",
    "Pepper, bell": "Pimiento morrón",
    "Pepper,_bell": "Pimiento morrón",
    "Potato": "Papa",
    "Tomato": "Tomate",

    // Patologías y estados
    "Apple scab": "Roña del manzano",
    "Black rot": "Podredumbre negra",
    "Cedar apple rust": "Roya del cedro y del manzano",
    "Cercospora leaf spot Gray leaf spot": "Mancha foliar por Cercospora y mancha gris",
    "Common rust": "Roya común",
    "Northern Leaf Blight": "Tizón norteño de la hoja",
    "Bacterial spot": "Mancha bacteriana",
    "Early blight": "Tizón temprano",
    "Late blight": "Tizón tardío",
    "Leaf Mold": "Moho de la hoja",
    "Septoria leaf spot": "Mancha foliar por Septoria",
    "Spider mites Two-spotted spider mite": "Ácaros / Arañuela roja",
    "Target Spot": "Mancha en diana",
    "Tomato Yellow Leaf Curl Virus": "Virus del rizado amarillo de la hoja",
    "Tomato mosaic virus": "Virus del mosaico del tomate",
    "healthy": "Sano (Sin patología detectada)"
};

// Función auxiliar para traducir y limpiar textos robustamente
function translateText(text) {
    if (!text) return "";
    let clean = text.replace(/___/g, " ").replace(/_/g, " ").replace(/\(|\)/g, "").trim();
    return translations[clean] || translations[text] || text;
}

function resetResults() {
    initialState.classList.remove('hidden');
    loadingState.classList.add('hidden');
    resultContent.classList.add('hidden');
}

// Envío a la API FastAPI
analyzeBtn.addEventListener('click', async () => {
    if (!selectedFile || analyzeBtn.disabled) return;

    if (!cropSelect.reportValidity()) return;
    const crop = cropSelect.value;
    analyzeBtn.disabled = true;
    cropSelect.disabled = true;
    removeImgBtn.disabled = true;

    initialState.classList.add('hidden');
    loadingState.classList.remove('hidden');
    resultContent.classList.add('hidden');

    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('crop', crop);

    try {
        const response = await fetch(API_URL, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        if (!response.ok) {
            alert(typeof data.detail === 'string' ? data.detail : 'No se pudo analizar la imagen.');
            resetResults();
            return;
        }
        renderResults(data);
    } catch (error) {
        alert('No se pudo conectar con el servidor de análisis. Inténtalo de nuevo.');
        resetResults();
    } finally {
        analyzeBtn.disabled = !selectedFile;
        cropSelect.disabled = false;
        removeImgBtn.disabled = false;
    }
});

const percentFormat = new Intl.NumberFormat('es', { maximumFractionDigits: 1 });

function evaluationPercent(count, total) {
    return percentFormat.format((count / total) * 100) + ' %';
}

function chartTrack(fraction, tag = 'div') {
    const track = document.createElement(tag);
    track.className = 'chart-track';
    track.setAttribute('aria-hidden', 'true');
    const fill = document.createElement('span');
    fill.style.setProperty('--share', (fraction * 100) + '%');
    track.append(fill);
    return track;
}

function renderEvaluationBars(id, rows, current) {
    const list = document.getElementById(id);
    list.replaceChildren(...rows.map(({ label, count, total, id: condition, tone }) => {
        const row = document.createElement('div');
        row.className = 'evaluation-stat';
        if (tone) row.dataset.tone = tone;
        if (condition === current && current) row.classList.add('evaluation-current');
        const title = document.createElement('dt');
        title.textContent = label;
        const numbers = document.createElement('dd');
        const percent = document.createElement('strong');
        percent.textContent = evaluationPercent(count, total);
        const fraction = document.createElement('span');
        fraction.textContent = count + ' de ' + total;
        numbers.append(percent, fraction);
        row.append(title, numbers, chartTrack(count / total, 'dd'));
        return row;
    }));
}

function renderEvaluation(data, isPotatoModel) {
    const stats = modelEvaluation[data.crop];
    const supported = stats && (isPotatoModel || (data.crop !== 'Potato' && data.model === 'ResNet50'));
    evaluationPanel.classList.toggle('hidden', !supported);
    if (!supported) return;
    evaluationPanel.open = true;

    const total = stats.total;
    const count = isPotatoModel ? stats.conclusive : stats.correct;
    const set = (id, value) => { document.getElementById(id).textContent = value; };
    document.getElementById('evaluationRing').style.setProperty('--share', (count / total * 100) + '%');
    set('evaluationPercent', evaluationPercent(count, total));
    set('evaluationCount', count + ' de ' + total + ' fotos');
    set('evaluationHeadline', isPotatoModel ? 'Respuestas concluyentes' : 'Aciertos en PlantVillage');
    set('evaluationRemainder', (total - count) + (isPotatoModel ? ' imágenes no concluyentes' : ' fotos clasificadas incorrectamente'));
    set('evaluationSource', isPotatoModel
        ? 'Prueba de MobileNetV2 con fotos de papa de Bengala, etiquetadas visualmente en una localidad.'
        : 'Resultados de PlantVillage para el cultivo seleccionado. En esta prueba, ResNet50 eligió entre las 23 clases.');

    const more = document.getElementById('evaluationMore');
    more.open = false;
    if (isPotatoModel) {
        const alerts = stats.alertsOnSymptoms + stats.alertsOnHealthy;
        set('evaluationBarsTitle', 'Alertas por tipo de hoja');
        renderEvaluationBars('evaluationBars', [
            {label:'Hojas con síntomas',count:stats.alertsOnSymptoms,total:stats.symptomatic},
            {label:'Hojas sanas',count:stats.alertsOnHealthy,total:stats.healthy,tone:'warning'},
        ]);
        set('evaluationMoreTitle', 'Distribución de las tres respuestas');
        set('evaluationMoreNote', 'Frecuencia de cada respuesta en las 240 fotos de Bengala.');
        renderEvaluationBars('evaluationMoreBars', [
            {id:'sin_signos_claros',label:'Sin signos claros',count:count - alerts,total},
            {id:'signos_compatibles',label:'Signos compatibles',count:alerts,total,tone:'warning'},
            {id:'no_concluyente',label:'Imagen no concluyente',count:total - count,total,tone:'neutral'},
        ], data.condition);
    } else {
        set('evaluationBarsTitle', 'Aciertos por condición en PlantVillage');
        const current = stats.conditions.find(row => row.id === data.condition);
        const other = stats.conditions.filter(row => row !== current);
        renderEvaluationBars('evaluationBars', current ? [current, ...other] : other, data.condition);
        set('evaluationMoreTitle', 'Prueba externa en PlantDoc');
        set('evaluationMoreNote', 'Muestra externa más pequeña. En esta evaluación, ResNet50 eligió entre las 23 clases sin recibir el cultivo.');
        renderEvaluationBars('evaluationMoreBars', [
            {label:'Aciertos en la primera predicción', ...stats.field},
        ]);
    }
}

function renderResults(data) {
    const isPotatoModel = data.crop === 'Potato' && data.model === 'MobileNetV2';
    const state = isPotatoModel ? potatoStates[data.condition] : undefined;
    badgeStatus.dataset.tone = state?.tone ?? '';
    resultIcon.className = 'fa-solid ' + (state?.icon ?? 'fa-leaf');
    conditionName.textContent = data.condition_name || translateText(data.condition || data.class_name);
    cropName.textContent = data.crop_name || translateText(data.crop);
    modelInfo.textContent = data.model;

    resultHelp.textContent = state?.help ?? '';
    resultHelp.classList.toggle('hidden', !state);
    renderEvaluation(data, isPotatoModel);

    loadingState.classList.add('hidden');
    resultContent.classList.remove('hidden');

    const hasConfidence = typeof data.confidence === 'number';
    confidenceBar.closest('.metric-box').classList.toggle('hidden', !hasConfidence);
    topPredictionsList.closest('.top-predictions').classList.toggle('hidden', !data.top_3?.length);
    const percentage = hasConfidence ? Math.round(data.confidence * 100) : 0;
    confidenceBar.style.width = `${percentage}%`;
    confidenceText.textContent = `${percentage}%`;

    // Renderizar Top 3 con nombres traducidos al español y cálculo corregido
    topPredictionsList.innerHTML = '';
    if (data.top_3 && Array.isArray(data.top_3)) {
        data.top_3.forEach((item) => {
            const li = document.createElement('li');
            const perc = Math.round((item.confidence || 0) * 100);
            const nombreCultivoTop = item.crop_name || translateText(item.crop);
            const nombreClaseTop = item.condition_name || translateText(item.condition || item.class_name);
            const label = document.createElement('span');
            label.textContent = nombreCultivoTop + ' — ' + nombreClaseTop;
            const score = document.createElement('strong');
            score.textContent = perc + '%';
            const heading = document.createElement('div');
            heading.className = 'score-heading';
            heading.append(label, score);

            li.append(heading, chartTrack(item.confidence ?? 0));
            topPredictionsList.appendChild(li);
        });
    }
}