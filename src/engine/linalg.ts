/**
 * Small vector and matrix helpers used by the network.
 *
 * A Matrix is an array of rows. For a layer, `weights[j][i]` is the weight
 * from input neuron i to output neuron j, so `weights` has shape
 * (outputs × inputs).
 */


export type Vector = number[];
export type Matrix = number[][];

export function zeros(length: number): Vector {
  return new Array<number>(length).fill(0);
}

export function zerosMatrix(rows: number, cols: number): Matrix {
  return Array.from({ length: rows }, () => zeros(cols));
}

/** Inner product of two equal-length vectors. */
export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) {
    sum += a[i] * b[i];
  }
  return sum;
}

/** matrix[j][i] += column[j] · row[i]. Used to add one sample's outer product. */
export function outerAdd(matrix: Matrix, column: ArrayLike<number>, row: ArrayLike<number>): void {
  for (let j = 0; j < column.length; j += 1) {
    const factor = column[j];
    if (factor === 0) continue;
    const target = matrix[j];
    for (let i = 0; i < row.length; i += 1) {
      target[i] += factor * row[i];
    }
  }
}

export function cloneVector(vector: ArrayLike<number>): Vector {
  return Array.from(vector);
}

export function cloneMatrix(matrix: Matrix): Matrix {
  return matrix.map((row) => row.slice());
}
