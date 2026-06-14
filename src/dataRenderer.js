/**
 * dataRenderer.js — Draws the 2D data plot with decision boundary heatmap.
 * Shows data points colored by class, and a background gradient representing
 * the network's predictions across the entire input space.
 */

const COLORS = {
  class0: '#ff3366',       // pink-red
  class1: '#00d4ff',       // cyan
  class0Light: '#ff6699',
  class1Light: '#66e5ff',
  gridBg: '#0d0d20',
  axisColor: '#4a4a6a',
  text: '#8888aa',
  labelText: '#aaaacc',
};

export class DataRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    // Offscreen canvas for the decision boundary heatmap
    this.heatmapCanvas = document.createElement('canvas');
    this.heatmapCtx = this.heatmapCanvas.getContext('2d');
    this.heatmapResolution = 40; // Grid resolution for boundary
    this.heatmapDirtyFrames = 0;
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = rect.width * dpr;
    this.canvas.height = rect.height * dpr;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.width = rect.width;
    this.height = rect.height;

    this.heatmapCanvas.width = this.heatmapResolution;
    this.heatmapCanvas.height = this.heatmapResolution;
  }

  /**
   * Draw the data plot with decision boundary.
   * @param {NeuralNetwork} nn
   * @param {{ data: Array, meta: object }} dataset
   */
  draw(nn, dataset) {
    const ctx = this.ctx;
    const { width, height } = this;

    ctx.clearRect(0, 0, width, height);

    const pad = 50;
    const plotW = width - pad * 2;
    const plotH = height - pad * 2;

    // Draw decision boundary heatmap (update every 3 frames for performance)
    this.heatmapDirtyFrames++;
    if (this.heatmapDirtyFrames >= 3) {
      this._updateHeatmap(nn);
      this.heatmapDirtyFrames = 0;
    }

    // Draw heatmap scaled to plot area
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.globalAlpha = 0.6;
    ctx.drawImage(this.heatmapCanvas, pad, pad, plotW, plotH);
    ctx.globalAlpha = 1;

    // Draw grid lines
    this._drawGrid(ctx, pad, plotW, plotH);

    // Draw axis labels
    this._drawAxes(ctx, pad, plotW, plotH, dataset.meta);

    // Draw data points
    const { data } = dataset;
    for (const point of data) {
      const px = pad + point.input[0] * plotW;
      const py = pad + (1 - point.input[1]) * plotH; // flip Y
      const cls = point.target[0];

      const color = cls === 1 ? COLORS.class1 : COLORS.class0;
      const lightColor = cls === 1 ? COLORS.class1Light : COLORS.class0Light;

      // Glow
      ctx.beginPath();
      ctx.arc(px, py, 7, 0, Math.PI * 2);
      const glow = ctx.createRadialGradient(px, py, 1, px, py, 7);
      glow.addColorStop(0, color);
      glow.addColorStop(1, 'transparent');
      ctx.fillStyle = glow;
      ctx.globalAlpha = 0.4;
      ctx.fill();
      ctx.globalAlpha = 1;

      // Dot
      ctx.beginPath();
      ctx.arc(px, py, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = lightColor;
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // Legend
    this._drawLegend(ctx, width, pad, dataset.meta);
  }

  /** Update the heatmap offscreen canvas */
  _updateHeatmap(nn) {
    const res = this.heatmapResolution;
    const ctx = this.heatmapCtx;
    const imageData = ctx.createImageData(res, res);

    for (let y = 0; y < res; y++) {
      for (let x = 0; x < res; x++) {
        const nx = x / (res - 1);
        const ny = 1 - y / (res - 1); // flip Y
        const prediction = nn.predict([nx, ny]);

        // Blend between class colors based on prediction
        const t = Math.max(0, Math.min(1, prediction));
        const r = Math.round(255 * (1 - t) * 0.9 + 0 * t);
        const g = Math.round(51 * (1 - t) * 0.5 + 212 * t * 0.8);
        const b = Math.round(102 * (1 - t) + 255 * t * 0.7);

        const idx = (y * res + x) * 4;
        imageData.data[idx] = r;
        imageData.data[idx + 1] = g;
        imageData.data[idx + 2] = b;
        imageData.data[idx + 3] = 180;
      }
    }

    ctx.putImageData(imageData, 0, 0);
  }

  /** Draw subtle grid lines */
  _drawGrid(ctx, pad, plotW, plotH) {
    ctx.strokeStyle = COLORS.axisColor;
    ctx.lineWidth = 0.5;
    ctx.globalAlpha = 0.2;

    const steps = 5;
    for (let i = 0; i <= steps; i++) {
      const x = pad + (i / steps) * plotW;
      const y = pad + (i / steps) * plotH;

      ctx.beginPath();
      ctx.moveTo(x, pad);
      ctx.lineTo(x, pad + plotH);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(pad, y);
      ctx.lineTo(pad + plotW, y);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // Border
    ctx.strokeStyle = COLORS.axisColor;
    ctx.lineWidth = 1;
    ctx.globalAlpha = 0.5;
    ctx.strokeRect(pad, pad, plotW, plotH);
    ctx.globalAlpha = 1;
  }

  /** Draw axis labels */
  _drawAxes(ctx, pad, plotW, plotH, meta) {
    ctx.fillStyle = COLORS.labelText;
    ctx.font = '12px "Inter", sans-serif';

    // X axis label
    ctx.textAlign = 'center';
    ctx.fillText(meta.xLabel, pad + plotW / 2, pad + plotH + 38);

    // Y axis label (rotated)
    ctx.save();
    ctx.translate(14, pad + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText(meta.yLabel, 0, 0);
    ctx.restore();

    // Tick marks
    ctx.fillStyle = COLORS.text;
    ctx.font = '9px "Inter", sans-serif';
    ctx.textAlign = 'center';
    for (let i = 0; i <= 4; i++) {
      const v = (i / 4).toFixed(1);
      const x = pad + (i / 4) * plotW;
      ctx.fillText(v, x, pad + plotH + 16);
    }
    ctx.textAlign = 'right';
    for (let i = 0; i <= 4; i++) {
      const v = (i / 4).toFixed(1);
      const y = pad + plotH - (i / 4) * plotH;
      ctx.fillText(v, pad - 8, y + 3);
    }
  }

  /** Draw class legend */
  _drawLegend(ctx, width, pad, meta) {
    const x = width - 140;
    const y = pad + 8;

    ctx.fillStyle = 'rgba(10, 10, 26, 0.8)';
    ctx.beginPath();
    ctx.roundRect(x - 8, y - 6, 136, 44, 6);
    ctx.fill();

    // Class 0
    ctx.beginPath();
    ctx.arc(x + 6, y + 7, 4, 0, Math.PI * 2);
    ctx.fillStyle = COLORS.class0Light;
    ctx.fill();
    ctx.fillStyle = '#ccccee';
    ctx.font = '11px "Inter", sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(meta.class0, x + 16, y + 11);

    // Class 1
    ctx.beginPath();
    ctx.arc(x + 6, y + 27, 4, 0, Math.PI * 2);
    ctx.fillStyle = COLORS.class1Light;
    ctx.fill();
    ctx.fillStyle = '#ccccee';
    ctx.fillText(meta.class1, x + 16, y + 31);
  }
}
