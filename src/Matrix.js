/**
 * Matrix.js — Lightweight matrix math utility for the neural network engine.
 * All matrices are stored as 2D arrays: matrix[row][col].
 */
export class Matrix {
  constructor(rows, cols) {
    this.rows = rows;
    this.cols = cols;
    this.data = Array.from({ length: rows }, () => new Float64Array(cols));
  }

  /** Create a Matrix from a 2D array */
  static from(arr) {
    const m = new Matrix(arr.length, arr[0].length);
    for (let i = 0; i < m.rows; i++) {
      for (let j = 0; j < m.cols; j++) {
        m.data[i][j] = arr[i][j];
      }
    }
    return m;
  }

  /** Create a Matrix from a flat array (single column) */
  static fromArray(arr) {
    const m = new Matrix(arr.length, 1);
    for (let i = 0; i < arr.length; i++) {
      m.data[i][0] = arr[i];
    }
    return m;
  }

  /** Convert to a flat array (first column) */
  toArray() {
    const arr = [];
    for (let i = 0; i < this.rows; i++) {
      arr.push(this.data[i][0]);
    }
    return arr;
  }

  /** Fill with random values in range [-range, range] using Xavier initialization */
  randomize(fanIn, fanOut) {
    const limit = Math.sqrt(6 / (fanIn + fanOut));
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < this.cols; j++) {
        this.data[i][j] = (Math.random() * 2 - 1) * limit;
      }
    }
    return this;
  }

  /** Fill with zeros */
  zero() {
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < this.cols; j++) {
        this.data[i][j] = 0;
      }
    }
    return this;
  }

  /** Clone this matrix */
  clone() {
    const m = new Matrix(this.rows, this.cols);
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < this.cols; j++) {
        m.data[i][j] = this.data[i][j];
      }
    }
    return m;
  }

  /** Matrix multiplication: A × B */
  static dot(a, b) {
    if (a.cols !== b.rows) {
      throw new Error(`Matrix.dot: incompatible shapes (${a.rows}×${a.cols}) × (${b.rows}×${b.cols})`);
    }
    const result = new Matrix(a.rows, b.cols);
    for (let i = 0; i < a.rows; i++) {
      for (let j = 0; j < b.cols; j++) {
        let sum = 0;
        for (let k = 0; k < a.cols; k++) {
          sum += a.data[i][k] * b.data[k][j];
        }
        result.data[i][j] = sum;
      }
    }
    return result;
  }

  /** Transpose */
  static transpose(m) {
    const result = new Matrix(m.cols, m.rows);
    for (let i = 0; i < m.rows; i++) {
      for (let j = 0; j < m.cols; j++) {
        result.data[j][i] = m.data[i][j];
      }
    }
    return result;
  }

  /** Element-wise addition: this + other */
  add(other) {
    if (other instanceof Matrix) {
      for (let i = 0; i < this.rows; i++) {
        for (let j = 0; j < this.cols; j++) {
          this.data[i][j] += other.data[i][j];
        }
      }
    } else {
      // Scalar
      for (let i = 0; i < this.rows; i++) {
        for (let j = 0; j < this.cols; j++) {
          this.data[i][j] += other;
        }
      }
    }
    return this;
  }

  /** Element-wise subtraction: A - B (static, returns new) */
  static subtract(a, b) {
    const result = new Matrix(a.rows, a.cols);
    for (let i = 0; i < a.rows; i++) {
      for (let j = 0; j < a.cols; j++) {
        result.data[i][j] = a.data[i][j] - b.data[i][j];
      }
    }
    return result;
  }

  /** Element-wise multiply (Hadamard product) */
  static multiply(a, b) {
    const result = new Matrix(a.rows, a.cols);
    for (let i = 0; i < a.rows; i++) {
      for (let j = 0; j < a.cols; j++) {
        result.data[i][j] = a.data[i][j] * b.data[i][j];
      }
    }
    return result;
  }

  /** Scalar multiply (in-place) */
  scale(scalar) {
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < this.cols; j++) {
        this.data[i][j] *= scalar;
      }
    }
    return this;
  }

  /** Apply a function to every element (in-place) */
  map(fn) {
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < this.cols; j++) {
        this.data[i][j] = fn(this.data[i][j], i, j);
      }
    }
    return this;
  }

  /** Static map — returns new matrix */
  static map(m, fn) {
    return m.clone().map(fn);
  }
}
