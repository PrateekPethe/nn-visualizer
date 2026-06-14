/**
 * main.js — Application entry point.
 * Wires up the neural network, renderers, controls, and the animation loop.
 */

import { NeuralNetwork } from './NeuralNetwork.js';
import { NetworkRenderer } from './networkRenderer.js';
import { DataRenderer } from './dataRenderer.js';
import { DATASETS } from './datasets.js';

// ─── State ───────────────────────────────────────────────────────
let nn;
let currentDataset;
let currentDatasetIndex = 0;
let isTraining = false;
let epochsPerFrame = 10;
let totalEpochs = 0;

// ─── DOM ─────────────────────────────────────────────────────────
const networkCanvas = document.getElementById('network-canvas');
const dataCanvas = document.getElementById('data-canvas');
const epochEl = document.getElementById('epoch-value');
const lossEl = document.getElementById('loss-value');
const accuracyEl = document.getElementById('accuracy-value');
const datasetBadge = document.getElementById('dataset-badge');
const datasetDescription = document.getElementById('dataset-description');
const playBtn = document.getElementById('btn-play');
const playLabel = document.getElementById('play-label');
const iconPlay = document.getElementById('icon-play');
const iconPause = document.getElementById('icon-pause');
const stepBtn = document.getElementById('btn-step');
const resetBtn = document.getElementById('btn-reset');
const lrSlider = document.getElementById('lr-slider');
const lrValue = document.getElementById('lr-value');
const speedSlider = document.getElementById('speed-slider');
const speedValue = document.getElementById('speed-value');
const datasetGrid = document.getElementById('dataset-grid');
const archEditor = document.getElementById('architecture-editor');
const addLayerBtn = document.getElementById('btn-add-layer');

// ─── Renderers ───────────────────────────────────────────────────
const networkRenderer = new NetworkRenderer(networkCanvas);
const dataRenderer = new DataRenderer(dataCanvas);

// ─── Initialize ──────────────────────────────────────────────────
function init() {
  // Load first dataset
  loadDataset(0);

  // Initialize network
  resetNetwork();

  // Build UI
  buildDatasetButtons();
  buildArchEditor();

  // Resize canvases
  handleResize();
  window.addEventListener('resize', handleResize);

  // Wire controls
  wireControls();

  // Start render loop
  requestAnimationFrame(loop);
}

function loadDataset(index) {
  currentDatasetIndex = index;
  const ds = DATASETS[index];
  currentDataset = ds.generate();
  datasetBadge.textContent = ds.label;
  datasetDescription.textContent = currentDataset.meta.description;
}

function resetNetwork() {
  const defaultLayers = [2, 6, 6, 1];
  nn = new NeuralNetwork(defaultLayers, {
    learningRate: parseFloat(lrSlider.value),
    activation: 'sigmoid',
  });
  totalEpochs = 0;
  epochEl.textContent = '0';
  lossEl.textContent = '—';
  accuracyEl.textContent = '—';
  buildArchEditor();
  // Do one feedforward to populate activations
  if (currentDataset && currentDataset.data.length > 0) {
    nn.feedForward(currentDataset.data[0].input);
  }
}

// ─── Render Loop ─────────────────────────────────────────────────
function loop() {
  // Train if playing
  if (isTraining && currentDataset) {
    for (let i = 0; i < epochsPerFrame; i++) {
      nn.trainEpoch(currentDataset.data);
      totalEpochs++;
    }
    updateStats();
  }

  // Draw
  networkRenderer.draw(nn);
  dataRenderer.draw(nn, currentDataset);

  requestAnimationFrame(loop);
}

function updateStats() {
  epochEl.textContent = totalEpochs.toLocaleString();
  lossEl.textContent = nn.totalLoss.toFixed(4);

  // Calculate accuracy
  let correct = 0;
  for (const point of currentDataset.data) {
    const pred = nn.predict(point.input);
    const predicted = pred >= 0.5 ? 1 : 0;
    if (predicted === point.target[0]) correct++;
  }
  const acc = (correct / currentDataset.data.length * 100).toFixed(1);
  accuracyEl.textContent = acc + '%';
}

// ─── Controls ────────────────────────────────────────────────────
function wireControls() {
  // Play/Pause
  playBtn.addEventListener('click', () => {
    isTraining = !isTraining;
    playBtn.classList.toggle('active', isTraining);
    playLabel.textContent = isTraining ? 'Pause' : 'Train';
    iconPlay.style.display = isTraining ? 'none' : 'block';
    iconPause.style.display = isTraining ? 'block' : 'none';
  });

  // Step
  stepBtn.addEventListener('click', () => {
    if (currentDataset) {
      nn.trainEpoch(currentDataset.data);
      totalEpochs++;
      updateStats();
    }
  });

  // Reset
  resetBtn.addEventListener('click', () => {
    isTraining = false;
    playBtn.classList.remove('active');
    playLabel.textContent = 'Train';
    iconPlay.style.display = 'block';
    iconPause.style.display = 'none';
    resetNetwork();
  });

  // Learning rate
  lrSlider.addEventListener('input', () => {
    const val = parseFloat(lrSlider.value);
    lrValue.textContent = val.toFixed(3);
    nn.learningRate = val;
  });

  // Speed
  speedSlider.addEventListener('input', () => {
    epochsPerFrame = parseInt(speedSlider.value);
    speedValue.textContent = epochsPerFrame;
  });

  // Add layer
  addLayerBtn.addEventListener('click', () => {
    nn.addHiddenLayer(4);
    totalEpochs = 0;
    buildArchEditor();
    if (currentDataset && currentDataset.data.length > 0) {
      nn.feedForward(currentDataset.data[0].input);
    }
  });
}

// ─── Dataset Buttons ─────────────────────────────────────────────
function buildDatasetButtons() {
  datasetGrid.innerHTML = '';
  DATASETS.forEach((ds, i) => {
    const btn = document.createElement('button');
    btn.className = 'dataset-btn' + (i === currentDatasetIndex ? ' active' : '');
    btn.textContent = ds.label;
    btn.addEventListener('click', () => {
      loadDataset(i);
      resetNetwork();
      // Update active state
      datasetGrid.querySelectorAll('.dataset-btn').forEach((b, j) => {
        b.classList.toggle('active', j === i);
      });
    });
    datasetGrid.appendChild(btn);
  });
}

// ─── Architecture Editor ─────────────────────────────────────────
function buildArchEditor() {
  archEditor.innerHTML = '';

  nn.layerSizes.forEach((size, i) => {
    const isInput = i === 0;
    const isOutput = i === nn.layerSizes.length - 1;

    const row = document.createElement('div');
    row.className = 'layer-row';
    if (isInput) row.classList.add('input-layer');
    if (isOutput) row.classList.add('output-layer');

    // Label
    const label = document.createElement('span');
    label.className = 'layer-label';
    if (isInput) label.textContent = 'Input';
    else if (isOutput) label.textContent = 'Output';
    else label.textContent = `Hidden ${i}`;
    row.appendChild(label);

    // Count
    const count = document.createElement('span');
    count.className = 'layer-count';
    count.textContent = size;
    row.appendChild(count);

    // Controls for hidden layers
    if (!isInput && !isOutput) {
      // Decrease
      const dec = document.createElement('button');
      dec.className = 'layer-btn';
      dec.textContent = '−';
      dec.title = 'Remove neuron';
      dec.addEventListener('click', () => {
        if (nn.layerSizes[i] > 1) {
          nn.setHiddenLayerSize(i - 1, nn.layerSizes[i] - 1);
          totalEpochs = 0;
          buildArchEditor();
          if (currentDataset && currentDataset.data.length > 0) {
            nn.feedForward(currentDataset.data[0].input);
          }
        }
      });
      row.appendChild(dec);

      // Increase
      const inc = document.createElement('button');
      inc.className = 'layer-btn';
      inc.textContent = '+';
      inc.title = 'Add neuron';
      inc.addEventListener('click', () => {
        if (nn.layerSizes[i] < 16) {
          nn.setHiddenLayerSize(i - 1, nn.layerSizes[i] + 1);
          totalEpochs = 0;
          buildArchEditor();
          if (currentDataset && currentDataset.data.length > 0) {
            nn.feedForward(currentDataset.data[0].input);
          }
        }
      });
      row.appendChild(inc);

      // Remove layer
      const remove = document.createElement('button');
      remove.className = 'layer-btn layer-remove';
      remove.textContent = '✕';
      remove.title = 'Remove layer';
      remove.addEventListener('click', () => {
        nn.removeHiddenLayer(i - 1);
        totalEpochs = 0;
        buildArchEditor();
        if (currentDataset && currentDataset.data.length > 0) {
          nn.feedForward(currentDataset.data[0].input);
        }
      });
      row.appendChild(remove);
    }

    archEditor.appendChild(row);
  });
}

// ─── Resize ──────────────────────────────────────────────────────
function handleResize() {
  networkRenderer.resize();
  dataRenderer.resize();
}

// ─── Start ───────────────────────────────────────────────────────
init();
