/**
 * networkRenderer.js — Draws the neural network graph on a Canvas.
 * Neurons are circles, weights are lines colored/thickness by value.
 * Activations make neurons glow.
 */

const COLORS = {
  bg: '#0a0a1a',
  neuronStroke: '#3a3a5c',
  neuronFill: '#12122a',
  positiveWeight: '#00d4ff',  // cyan
  negativeWeight: '#ff3366',  // pink-red
  text: '#8888aa',
  activeGlow: '#00ff88',
  inputGlow: '#ffaa00',
  outputGlow: '#aa66ff',
  labelBg: 'rgba(10, 10, 26, 0.85)',
};

export class NetworkRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.animFrame = 0;
    // Particle system for data flow visualization
    this.particles = [];
    this.showDataFlow = true;
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = rect.width * dpr;
    this.canvas.height = rect.height * dpr;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.width = rect.width;
    this.height = rect.height;
  }

  /**
   * Draw the full network.
   * @param {NeuralNetwork} nn — The neural network instance
   */
  draw(nn) {
    this.animFrame++;
    const ctx = this.ctx;
    const { width, height } = this;

    // Clear
    ctx.clearRect(0, 0, width, height);

    const layerSizes = nn.layerSizes;
    const numLayers = layerSizes.length;
    const activations = nn.getActivationsFlat();

    // Calculate node positions
    const padX = 70;
    const padY = 40;
    const layerSpacing = (width - padX * 2) / (numLayers - 1);
    const positions = []; // positions[layer][neuron] = {x, y}

    for (let l = 0; l < numLayers; l++) {
      const size = layerSizes[l];
      const maxDisplay = Math.min(size, 12); // Cap display for very large layers
      const nodeSpacing = Math.min(36, (height - padY * 2) / (maxDisplay + 1));
      const layerHeight = nodeSpacing * (maxDisplay - 1);
      const startY = (height - layerHeight) / 2;
      const x = padX + l * layerSpacing;

      positions[l] = [];
      for (let n = 0; n < maxDisplay; n++) {
        positions[l][n] = {
          x,
          y: startY + n * nodeSpacing,
        };
      }
    }

    // Draw weights (connections)
    for (let l = 0; l < nn.weights.length; l++) {
      const w = nn.weights[l];
      const fromNodes = positions[l];
      const toNodes = positions[l + 1];

      for (let to = 0; to < toNodes.length; to++) {
        for (let from = 0; from < fromNodes.length; from++) {
          if (to >= w.rows || from >= w.cols) continue;
          const weight = w.data[to][from];
          const absWeight = Math.abs(weight);
          const alpha = Math.min(1, absWeight * 1.5);
          const thickness = Math.max(0.5, Math.min(3.5, absWeight * 2.5));

          const color = weight > 0 ? COLORS.positiveWeight : COLORS.negativeWeight;

          ctx.beginPath();
          ctx.moveTo(fromNodes[from].x, fromNodes[from].y);
          ctx.lineTo(toNodes[to].x, toNodes[to].y);
          ctx.strokeStyle = color;
          ctx.globalAlpha = 0.15 + alpha * 0.55;
          ctx.lineWidth = thickness;
          ctx.stroke();
          ctx.globalAlpha = 1;
        }
      }
    }

    // Draw particles (data flow)
    if (this.showDataFlow && activations.length > 1) {
      this._updateParticles(positions, nn);
      this._drawParticles(ctx);
    }

    // Draw neurons
    for (let l = 0; l < numLayers; l++) {
      const nodes = positions[l];
      const acts = activations[l] || [];

      for (let n = 0; n < nodes.length; n++) {
        const { x, y } = nodes[n];
        const activation = acts[n] !== undefined ? acts[n] : 0;
        const radius = 14;

        // Glow effect
        let glowColor;
        if (l === 0) glowColor = COLORS.inputGlow;
        else if (l === numLayers - 1) glowColor = COLORS.outputGlow;
        else glowColor = COLORS.activeGlow;

        const glowIntensity = Math.abs(activation);
        if (glowIntensity > 0.05) {
          const gradient = ctx.createRadialGradient(x, y, radius * 0.5, x, y, radius * 3);
          gradient.addColorStop(0, this._withAlpha(glowColor, glowIntensity * 0.5));
          gradient.addColorStop(1, this._withAlpha(glowColor, 0));
          ctx.beginPath();
          ctx.arc(x, y, radius * 3, 0, Math.PI * 2);
          ctx.fillStyle = gradient;
          ctx.fill();
        }

        // Neuron body
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        const bodyGradient = ctx.createRadialGradient(x - 3, y - 3, 2, x, y, radius);
        bodyGradient.addColorStop(0, this._lerpColor('#1a1a3a', glowColor, glowIntensity * 0.5));
        bodyGradient.addColorStop(1, COLORS.neuronFill);
        ctx.fillStyle = bodyGradient;
        ctx.fill();
        ctx.strokeStyle = this._lerpColor(COLORS.neuronStroke, glowColor, glowIntensity * 0.6);
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // Activation value text
        ctx.fillStyle = '#ccccee';
        ctx.font = '9px "JetBrains Mono", "Fira Code", monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(activation.toFixed(2), x, y);
      }
    }

    // Layer labels
    const layerLabels = ['Input', ...Array.from({ length: numLayers - 2 }, (_, i) => `Hidden ${i + 1}`), 'Output'];
    for (let l = 0; l < numLayers; l++) {
      const x = positions[l][0]?.x || padX + l * layerSpacing;
      const y = 18;

      ctx.fillStyle = COLORS.text;
      ctx.font = 'bold 11px "Inter", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(layerLabels[l], x, y);

      // Neuron count
      ctx.font = '10px "Inter", sans-serif';
      ctx.fillStyle = '#6666aa';
      ctx.fillText(`(${layerSizes[l]})`, x, y + 14);
    }
  }

  /** Manage flowing particles to visualize data movement */
  _updateParticles(positions, nn) {
    // Spawn new particles every few frames
    if (this.animFrame % 6 === 0 && positions.length >= 2) {
      const fromLayer = Math.floor(Math.random() * (positions.length - 1));
      const fromNode = Math.floor(Math.random() * positions[fromLayer].length);
      const toNode = Math.floor(Math.random() * positions[fromLayer + 1].length);
      
      const from = positions[fromLayer][fromNode];
      const to = positions[fromLayer + 1][toNode];
      if (from && to) {
        // Get weight for this connection to determine color
        let weight = 0;
        if (nn.weights[fromLayer] && toNode < nn.weights[fromLayer].rows && fromNode < nn.weights[fromLayer].cols) {
          weight = nn.weights[fromLayer].data[toNode][fromNode];
        }
        this.particles.push({
          x: from.x, y: from.y,
          tx: to.x, ty: to.y,
          progress: 0,
          speed: 0.015 + Math.random() * 0.015,
          weight,
        });
      }
    }

    // Update particles
    for (let i = this.particles.length - 1; i >= 0; i--) {
      this.particles[i].progress += this.particles[i].speed;
      if (this.particles[i].progress >= 1) {
        this.particles.splice(i, 1);
      }
    }

    // Limit count
    if (this.particles.length > 60) {
      this.particles.splice(0, this.particles.length - 60);
    }
  }

  /** Draw particles */
  _drawParticles(ctx) {
    for (const p of this.particles) {
      const t = p.progress;
      const x = p.x + (p.tx - p.x) * t;
      const y = p.y + (p.ty - p.y) * t;
      const color = p.weight > 0 ? COLORS.positiveWeight : COLORS.negativeWeight;
      const alpha = Math.sin(t * Math.PI); // Fade in and out

      ctx.beginPath();
      ctx.arc(x, y, 2.5, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.globalAlpha = alpha * 0.8;
      ctx.fill();
      ctx.globalAlpha = 1;
    }
  }

  /** Hex color with alpha */
  _withAlpha(hex, alpha) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r},${g},${b},${alpha})`;
  }

  /** Lerp between two hex colors */
  _lerpColor(a, b, t) {
    const ar = parseInt(a.slice(1, 3), 16), ag = parseInt(a.slice(3, 5), 16), ab = parseInt(a.slice(5, 7), 16);
    const br = parseInt(b.slice(1, 3), 16), bg = parseInt(b.slice(3, 5), 16), bb = parseInt(b.slice(5, 7), 16);
    const r = Math.round(ar + (br - ar) * t);
    const g = Math.round(ag + (bg - ag) * t);
    const blue = Math.round(ab + (bb - ab) * t);
    return `rgb(${r},${g},${blue})`;
  }
}
