import { Matrix } from './Matrix.js';

/**
 * NeuralNetwork.js — A from-scratch Multi-Layer Perceptron.
 * Supports dynamic architecture changes, exposes all internal state
 * for visualization (weights, biases, activations, errors).
 */

// Activation functions
function sigmoid(x) {
  return 1 / (1 + Math.exp(-Math.max(-500, Math.min(500, x))));
}
function sigmoidDerivative(y) {
  // y is already sigmoid(x)
  return y * (1 - y);
}
function relu(x) {
  return Math.max(0, x);
}
function reluDerivative(y) {
  return y > 0 ? 1 : 0;
}

const ACTIVATIONS = {
  sigmoid: { fn: sigmoid, dfn: sigmoidDerivative },
  relu: { fn: relu, dfn: reluDerivative },
};

export class NeuralNetwork {
  /**
   * @param {number[]} layerSizes — e.g., [2, 4, 4, 1] means 2 inputs, two hidden layers of 4, 1 output
   * @param {object} opts — { learningRate, activation }
   */
  constructor(layerSizes, opts = {}) {
    this.learningRate = opts.learningRate ?? 0.1;
    this.activationName = opts.activation ?? 'sigmoid';
    this.activation = ACTIVATIONS[this.activationName];
    this.epoch = 0;
    this.totalLoss = 0;
    this._buildNetwork(layerSizes);
  }

  /** (Re-)build weights and biases from a layer size array */
  _buildNetwork(layerSizes) {
    this.layerSizes = [...layerSizes];
    this.weights = [];
    this.biases = [];
    // Activations and pre-activations stored per-layer during feedforward
    this.layerOutputs = [];
    this.layerInputs = [];

    for (let i = 0; i < layerSizes.length - 1; i++) {
      const w = new Matrix(layerSizes[i + 1], layerSizes[i]);
      w.randomize(layerSizes[i], layerSizes[i + 1]);
      this.weights.push(w);

      const b = new Matrix(layerSizes[i + 1], 1);
      b.zero();
      this.biases.push(b);
    }
    this.epoch = 0;
    this.totalLoss = 0;
  }

  /** Dynamically add a hidden layer at position `index` (0 = first hidden) */
  addHiddenLayer(neuronCount, index = null) {
    const sizes = [...this.layerSizes];
    const pos = index !== null ? index + 1 : sizes.length - 1; // +1 to skip input layer
    sizes.splice(pos, 0, neuronCount);
    this._buildNetwork(sizes);
  }

  /** Remove hidden layer at position `index` (0 = first hidden) */
  removeHiddenLayer(index) {
    if (this.layerSizes.length <= 2) return; // Must keep input + output
    const sizes = [...this.layerSizes];
    sizes.splice(index + 1, 1); // +1 to skip input layer
    this._buildNetwork(sizes);
  }

  /** Set neuron count for a specific hidden layer */
  setHiddenLayerSize(index, neuronCount) {
    const sizes = [...this.layerSizes];
    sizes[index + 1] = Math.max(1, neuronCount);
    this._buildNetwork(sizes);
  }

  /** Feed an input through the network and return the output */
  feedForward(inputArray) {
    let current = Matrix.fromArray(inputArray);
    this.layerOutputs = [current.clone()];
    this.layerInputs = [current.clone()];

    for (let i = 0; i < this.weights.length; i++) {
      const z = Matrix.dot(this.weights[i], current);
      z.add(this.biases[i]);
      this.layerInputs.push(z.clone());

      // Apply activation
      const activated = z.clone().map(v => this.activation.fn(v));
      this.layerOutputs.push(activated.clone());
      current = activated;
    }

    return current.toArray();
  }

  /** Backpropagation: train on a single sample */
  train(inputArray, targetArray) {
    // Forward pass
    this.feedForward(inputArray);

    const target = Matrix.fromArray(targetArray);
    const output = this.layerOutputs[this.layerOutputs.length - 1];

    // Calculate loss (MSE)
    let loss = 0;
    for (let i = 0; i < target.rows; i++) {
      const diff = target.data[i][0] - output.data[i][0];
      loss += diff * diff;
    }
    this.totalLoss = loss / target.rows;

    // Backward pass
    let errors = Matrix.subtract(target, output);

    for (let i = this.weights.length - 1; i >= 0; i--) {
      const outputs = this.layerOutputs[i + 1];

      // Gradient = errors * activation'(outputs)
      const gradients = Matrix.map(outputs, v => this.activation.dfn(v));
      gradients.data.forEach((row, r) => {
        row.forEach((_, c) => {
          gradients.data[r][c] *= errors.data[r][c];
        });
      });
      gradients.scale(this.learningRate);

      // Deltas = gradients × inputs^T
      const inputsT = Matrix.transpose(this.layerOutputs[i]);
      const deltas = Matrix.dot(gradients, inputsT);

      // Update weights and biases
      this.weights[i].add(deltas);
      this.biases[i].add(gradients);

      // Propagate errors to previous layer
      if (i > 0) {
        const wT = Matrix.transpose(this.weights[i]);
        errors = Matrix.dot(wT, errors);
      }
    }

    this.epoch++;
  }

  /** Train on an entire dataset for one epoch */
  trainEpoch(dataset) {
    // Shuffle for stochastic gradient descent
    const shuffled = [...dataset].sort(() => Math.random() - 0.5);
    for (const { input, target } of shuffled) {
      this.train(input, target);
    }
  }

  /** Predict class (returns 0 or 1 for binary) */
  predict(inputArray) {
    const output = this.feedForward(inputArray);
    return output[0];
  }

  /** Get all weights as flat arrays for visualization */
  getWeightsFlat() {
    return this.weights.map(w => {
      const flat = [];
      for (let i = 0; i < w.rows; i++) {
        for (let j = 0; j < w.cols; j++) {
          flat.push(w.data[i][j]);
        }
      }
      return flat;
    });
  }

  /** Get all activations as flat arrays for visualization */
  getActivationsFlat() {
    return this.layerOutputs.map(layer => {
      const flat = [];
      for (let i = 0; i < layer.rows; i++) {
        flat.push(layer.data[i][0]);
      }
      return flat;
    });
  }
}
