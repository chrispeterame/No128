// Eigenvalue calculator using QR algorithm with implicit double shift
// Supports matrices up to order 10 with complex eigenvalue detection

const Eigen = {

  // Reduce matrix to upper Hessenberg form (in-place)
  hessenberg(A) {
    const n = A.length;
    const H = A.map(r => [...r]);
    for (let k = 0; k < n - 2; k++) {
      // Find pivot in column k below subdiagonal
      let maxVal = Math.abs(H[k + 1][k]);
      let maxRow = k + 1;
      for (let i = k + 2; i < n; i++) {
        if (Math.abs(H[i][k]) > maxVal) {
          maxVal = Math.abs(H[i][k]);
          maxRow = i;
        }
      }
      if (maxVal < 1e-15) continue;

      // Swap rows and columns
      if (maxRow !== k + 1) {
        [H[k + 1], H[maxRow]] = [H[maxRow], H[k + 1]];
        for (let i = 0; i < n; i++) {
          [H[i][k + 1], H[i][maxRow]] = [H[i][maxRow], H[i][k + 1]];
        }
      }

      // Householder elimination
      const x = [];
      for (let i = k + 1; i < n; i++) x.push(H[i][k]);
      const normX = Math.sqrt(x.reduce((s, v) => s + v * v, 0));
      if (normX < 1e-15) continue;

      const sign = x[0] >= 0 ? 1 : -1;
      x[0] += sign * normX;
      const normV = Math.sqrt(x.reduce((s, v) => s + v * v, 0));
      if (normV < 1e-15) continue;
      for (let i = 0; i < x.length; i++) x[i] /= normV;

      // H = H - 2*v*v^T*H (rows k+1 to n-1)
      for (let j = 0; j < n; j++) {
        let dot = 0;
        for (let i = 0; i < x.length; i++) dot += x[i] * H[k + 1 + i][j];
        for (let i = 0; i < x.length; i++) H[k + 1 + i][j] -= 2 * dot * x[i];
      }
      // H = H - 2*H*v*v^T (columns k+1 to n-1)
      for (let i = 0; i < n; i++) {
        let dot = 0;
        for (let j = 0; j < x.length; j++) dot += H[i][k + 1 + j] * x[j];
        for (let j = 0; j < x.length; j++) H[i][k + 1 + j] -= 2 * dot * x[j];
      }
    }
    // Clean up near-zero sub-Hessenberg entries
    for (let i = 0; i < n; i++)
      for (let j = 0; j < i - 1; j++) H[i][j] = 0;
    return H;
  },

  // QR iteration on Hessenberg matrix to quasi-upper-triangular (real Schur) form
  qrIteration(H) {
    const n = H.length;
    const T = H.map(r => [...r]);
    if (n <= 1) return T;
    if (n === 2) return T;

    const maxIter = 100 * n;
    let p = n; // active submatrix is T[0..p-1]

    for (let iter = 0; iter < maxIter && p > 2; iter++) {
      // Check for deflation at bottom
      if (Math.abs(T[p - 1][p - 2]) < 1e-12 * (Math.abs(T[p - 2][p - 2]) + Math.abs(T[p - 1][p - 1]) + 1e-30)) {
        T[p - 1][p - 2] = 0;
        p--;
        continue;
      }
      // Check for 2x2 block deflation
      if (p >= 3 && Math.abs(T[p - 2][p - 3]) < 1e-12 * (Math.abs(T[p - 3][p - 3]) + Math.abs(T[p - 2][p - 2]) + 1e-30)) {
        T[p - 2][p - 3] = 0;
        p -= 2;
        continue;
      }

      // Wilkinson double shift using bottom 2x2 block
      const a = T[p - 2][p - 2], b = T[p - 2][p - 1];
      const c = T[p - 1][p - 2], d = T[p - 1][p - 1];
      const tr = a + d;
      const det = a * d - b * c;

      // First shifted QR step: x = T^2 - tr*T + det*I applied to first column
      let x = T[0][0] * T[0][0] + T[0][1] * T[1][0] - tr * T[0][0] + det;
      let y = T[1][0] * (T[0][0] + T[1][1] - tr);
      let z = T[1][0] * T[2][1];

      // Implicit double shift QR step (Francis)
      for (let k = -1; k < p - 3; k++) {
        // Construct Householder reflector for [x, y, z]^T
        const vec = [x, y, z];
        const normV = Math.sqrt(vec.reduce((s, v) => s + v * v, 0));
        if (normV < 1e-30) { x = T[k + 2][k + 1]; y = T[k + 3][k + 1]; if (k + 4 < p) z = T[k + 4][k + 1]; else z = 0; continue; }

        const sign = vec[0] >= 0 ? 1 : -1;
        vec[0] += sign * normV;
        const nv = Math.sqrt(vec.reduce((s, v) => s + v * v, 0));
        if (nv < 1e-30) { x = T[k + 2][k + 1]; y = T[k + 3][k + 1]; if (k + 4 < p) z = T[k + 4][k + 1]; else z = 0; continue; }
        for (let i = 0; i < 3; i++) vec[i] /= nv;

        const r1 = Math.max(0, k);
        const r2 = Math.min(p - 1, k + 4);

        // Apply from left: rows k+1..k+3
        for (let j = r1; j < p; j++) {
          let dot = 0;
          for (let i = 0; i < 3; i++) dot += vec[i] * T[k + 1 + i][j];
          for (let i = 0; i < 3; i++) T[k + 1 + i][j] -= 2 * dot * vec[i];
        }
        // Apply from right: columns k+1..k+3
        for (let i = 0; i < r2 + 1; i++) {
          let dot = 0;
          for (let j = 0; j < 3; j++) dot += T[i][k + 1 + j] * vec[j];
          for (let j = 0; j < 3; j++) T[i][k + 1 + j] -= 2 * dot * vec[j];
        }

        x = T[k + 2][k + 1];
        y = T[k + 3][k + 1];
        if (k + 4 < p) z = T[k + 4][k + 1]; else z = 0;
      }

      // Final 2x2 Householder
      if (p >= 3) {
        const k = p - 3;
        const vec = [x, y];
        const normV = Math.sqrt(vec.reduce((s, v) => s + v * v, 0));
        if (normV > 1e-30) {
          const sign = vec[0] >= 0 ? 1 : -1;
          vec[0] += sign * normV;
          const nv = Math.sqrt(vec.reduce((s, v) => s + v * v, 0));
          if (nv > 1e-30) {
            for (let i = 0; i < 2; i++) vec[i] /= nv;
            for (let j = Math.max(0, k); j < p; j++) {
              let dot = vec[0] * T[k + 1][j] + vec[1] * T[k + 2][j];
              T[k + 1][j] -= 2 * dot * vec[0];
              T[k + 2][j] -= 2 * dot * vec[1];
            }
            for (let i = 0; i < Math.min(p, k + 3); i++) {
              let dot = T[i][k + 1] * vec[0] + T[i][k + 2] * vec[1];
              T[i][k + 1] -= 2 * dot * vec[0];
              T[i][k + 2] -= 2 * dot * vec[1];
            }
          }
        }
      }

      // Zero out below subdiagonal
      for (let i = 0; i < p; i++)
        for (let j = 0; j < i - 1; j++) T[i][j] = 0;
    }

    // Handle remaining 2x2 block
    if (p === 2) {
      // nothing extra needed
    }

    return T;
  },

  // Extract eigenvalues from quasi-upper-triangular (real Schur) form
  extractEigenvalues(T) {
    const n = T.length;
    const eigenvalues = []; // each entry: { re, im }

    let i = 0;
    while (i < n) {
      if (i === n - 1 || Math.abs(T[i + 1][i]) < 1e-10 * (Math.abs(T[i][i]) + Math.abs(T[i + 1][i + 1]) + 1e-30)) {
        // 1x1 block: real eigenvalue
        T[i + 1] && (T[i + 1][i] = 0);
        eigenvalues.push({ re: T[i][i], im: 0 });
        i += 1;
      } else {
        // 2x2 block: possibly complex eigenvalues
        const a = T[i][i], b = T[i][i + 1];
        const c = T[i + 1][i], d = T[i + 1][i + 1];
        const tr = a + d;
        const det = a * d - b * c;
        const disc = tr * tr - 4 * det;
        if (disc >= 0) {
          const sq = Math.sqrt(disc);
          eigenvalues.push({ re: (tr + sq) / 2, im: 0 });
          eigenvalues.push({ re: (tr - sq) / 2, im: 0 });
        } else {
          const sq = Math.sqrt(-disc);
          eigenvalues.push({ re: tr / 2, im: sq / 2 });
          eigenvalues.push({ re: tr / 2, im: -sq / 2 });
        }
        i += 2;
      }
    }
    return eigenvalues;
  },

  // Main function: compute eigenvalues of a square matrix
  compute(matrix) {
    const n = matrix.length;
    if (n === 1) return [{ re: matrix[0][0], im: 0 }];

    // Special case: 2x2
    if (n === 2) {
      const a = matrix[0][0], b = matrix[0][1];
      const c = matrix[1][0], d = matrix[1][1];
      const tr = a + d;
      const det = a * d - b * c;
      const disc = tr * tr - 4 * det;
      if (disc >= 0) {
        const sq = Math.sqrt(disc);
        return [{ re: (tr + sq) / 2, im: 0 }, { re: (tr - sq) / 2, im: 0 }];
      } else {
        const sq = Math.sqrt(-disc);
        return [{ re: tr / 2, im: sq / 2 }, { re: tr / 2, im: -sq / 2 }];
      }
    }

    const H = this.hessenberg(matrix);
    const T = this.qrIteration(H);
    return this.extractEigenvalues(T);
  },

  // Format complex number for display
  formatComplex(ev, precision = 6) {
    const re = parseFloat(ev.re.toPrecision(precision));
    const im = parseFloat(ev.im.toPrecision(precision));
    if (Math.abs(im) < 1e-10) return re.toString();
    if (Math.abs(re) < 1e-10) {
      if (Math.abs(im - 1) < 1e-10) return 'i';
      if (Math.abs(im + 1) < 1e-10) return '-i';
      return im + 'i';
    }
    const sign = im >= 0 ? ' + ' : ' - ';
    const absIm = Math.abs(im);
    const imStr = Math.abs(absIm - 1) < 1e-10 ? '' : absIm.toString();
    return re + sign + imStr + 'i';
  },

  // Group eigenvalues by (approximate) equality
  groupEigenvalues(eigenvalues) {
    const groups = [];
    const used = new Array(eigenvalues.length).fill(false);
    for (let i = 0; i < eigenvalues.length; i++) {
      if (used[i]) continue;
      const group = { value: eigenvalues[i], multiplicity: 1 };
      used[i] = true;
      for (let j = i + 1; j < eigenvalues.length; j++) {
        if (used[j]) continue;
        if (Math.abs(eigenvalues[i].re - eigenvalues[j].re) < 1e-6 &&
            Math.abs(eigenvalues[i].im - eigenvalues[j].im) < 1e-6) {
          group.multiplicity++;
          used[j] = true;
        }
      }
      groups.push(group);
    }
    return groups;
  }
};

// Export for both browser and Node
if (typeof module !== 'undefined') module.exports = Eigen;
