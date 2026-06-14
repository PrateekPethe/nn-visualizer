/**
 * datasets.js — Real-world-inspired dummy datasets for 2D binary classification.
 * Each dataset returns an array of { input: [x, y], target: [0 or 1] }
 * plus metadata for display (axis labels, description).
 */

/** Utility: seeded random for reproducibility */
function seededRandom(seed) {
  let s = seed;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

/** Normalize all data points into [0, 1] range */
function normalize(data) {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const d of data) {
    minX = Math.min(minX, d.input[0]);
    maxX = Math.max(maxX, d.input[0]);
    minY = Math.min(minY, d.input[1]);
    maxY = Math.max(maxY, d.input[1]);
  }
  const rangeX = maxX - minX || 1;
  const rangeY = maxY - minY || 1;
  return data.map(d => ({
    input: [(d.input[0] - minX) / rangeX, (d.input[1] - minY) / rangeY],
    target: d.target,
  }));
}

/**
 * XOR Dataset — The classic non-linearly separable problem.
 */
export function generateXOR(count = 200) {
  const rng = seededRandom(42);
  const data = [];
  for (let i = 0; i < count; i++) {
    const x = rng();
    const y = rng();
    const cls = (x > 0.5) !== (y > 0.5) ? 1 : 0;
    // Add some noise
    data.push({
      input: [x + (rng() - 0.5) * 0.05, y + (rng() - 0.5) * 0.05],
      target: [cls],
    });
  }
  return {
    data: normalize(data),
    meta: {
      name: 'XOR Pattern',
      xLabel: 'X',
      yLabel: 'Y',
      class0: 'Class A',
      class1: 'Class B',
      description: 'The classic XOR problem — a non-linearly separable dataset that requires at least one hidden layer to solve.',
    },
  };
}

/**
 * Spiral Dataset — Two interleaving spirals (hard problem).
 */
export function generateSpiral(count = 300) {
  const data = [];
  const halfCount = Math.floor(count / 2);
  for (let cls = 0; cls <= 1; cls++) {
    for (let i = 0; i < halfCount; i++) {
      const t = (i / halfCount) * Math.PI * 2.5;
      const r = (i / halfCount) * 0.45 + 0.05;
      const noise = (Math.random() - 0.5) * 0.08;
      const angle = t + cls * Math.PI;
      data.push({
        input: [
          0.5 + r * Math.cos(angle) + noise,
          0.5 + r * Math.sin(angle) + noise,
        ],
        target: [cls],
      });
    }
  }
  return {
    data: normalize(data),
    meta: {
      name: 'Spiral',
      xLabel: 'X',
      yLabel: 'Y',
      class0: 'Spiral A',
      class1: 'Spiral B',
      description: 'Two interleaving spirals — a stress-test that requires deeper networks and more training epochs.',
    },
  };
}

/**
 * Medical Diagnosis — Blood Pressure vs Cholesterol for heart disease risk.
 */
export function generateMedical(count = 200) {
  const rng = seededRandom(123);
  const data = [];
  for (let i = 0; i < count; i++) {
    const bp = 80 + rng() * 120; // 80-200 mmHg
    const chol = 100 + rng() * 200; // 100-300 mg/dL
    // Higher BP + higher cholesterol = at risk
    // Decision boundary: a tilted ellipse
    const risk = ((bp - 140) / 40) ** 2 + ((chol - 200) / 60) ** 2;
    const cls = risk < 1.2 + (rng() - 0.5) * 0.3 ? 1 : 0;
    data.push({ input: [bp, chol], target: [cls] });
  }
  return {
    data: normalize(data),
    meta: {
      name: 'Medical Diagnosis',
      xLabel: 'Blood Pressure (mmHg)',
      yLabel: 'Cholesterol (mg/dL)',
      class0: 'Healthy',
      class1: 'At Risk',
      description: 'Predicting heart disease risk based on blood pressure and cholesterol. Inspired by real clinical datasets.',
    },
  };
}

/**
 * Loan Approval — Income vs Credit Score.
 */
export function generateLoan(count = 200) {
  const rng = seededRandom(456);
  const data = [];
  for (let i = 0; i < count; i++) {
    const income = 20000 + rng() * 130000; // $20k-$150k
    const creditScore = 300 + rng() * 550; // 300-850
    // Nonlinear boundary: need both decent income AND good credit
    const score = (income / 100000) * 0.6 + (creditScore / 850) * 0.4;
    const noise = (rng() - 0.5) * 0.15;
    const cls = score + noise > 0.55 ? 1 : 0;
    data.push({ input: [income, creditScore], target: [cls] });
  }
  return {
    data: normalize(data),
    meta: {
      name: 'Loan Approval',
      xLabel: 'Income ($)',
      yLabel: 'Credit Score',
      class0: 'Denied',
      class1: 'Approved',
      description: 'A bank\'s loan approval decision based on income and credit score. The boundary isn\'t perfectly linear — edge cases exist.',
    },
  };
}

/**
 * Spam Detection — Word Frequency vs Link Count.
 */
export function generateSpam(count = 200) {
  const rng = seededRandom(789);
  const data = [];
  for (let i = 0; i < count; i++) {
    const wordFreq = rng() * 10; // suspicious word frequency
    const linkCount = rng() * 20; // number of links
    // Spam tends to have high word freq AND/OR many links (complex boundary)
    const spamScore = 0.3 * wordFreq / 10 + 0.4 * linkCount / 20 + 0.3 * (wordFreq * linkCount) / 200;
    const noise = (rng() - 0.5) * 0.12;
    const cls = spamScore + noise > 0.4 ? 1 : 0;
    data.push({ input: [wordFreq, linkCount], target: [cls] });
  }
  return {
    data: normalize(data),
    meta: {
      name: 'Spam Detection',
      xLabel: 'Suspicious Word Freq.',
      yLabel: 'Link Count',
      class0: 'Not Spam',
      class1: 'Spam',
      description: 'Classifying emails as spam based on suspicious keyword frequency and embedded link count. The interaction effect creates a curved boundary.',
    },
  };
}

/** All datasets in order */
export const DATASETS = [
  { id: 'xor', label: 'XOR Pattern', generate: generateXOR },
  { id: 'spiral', label: 'Spiral', generate: generateSpiral },
  { id: 'medical', label: 'Medical Diagnosis', generate: generateMedical },
  { id: 'loan', label: 'Loan Approval', generate: generateLoan },
  { id: 'spam', label: 'Spam Detection', generate: generateSpam },
];
