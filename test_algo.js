// Francis Double-Shift Implicit QR Algorithm for Eigenvalues
// Uses cubic solver for 3x3 blocks, Francis step for larger blocks

function eigenvalues(matrix) {
    const n = matrix.length;
    if (n === 0) return [];
    if (n === 1) return [{re: matrix[0][0], im: 0}];

    const H = matrix.map(r => r.slice());
    hessenberg(H, n);

    const eigs = [];
    const stk = [[0, n - 1]];
    const eps = 2.22e-16;

    while (stk.length > 0) {
        let [lo, hi] = stk.pop();
        let iter = 0;
        const maxIter = 300 * (hi - lo + 1);

        while (lo <= hi) {
            if (++iter > maxIter) {
                // Force extraction of remaining eigenvalues
                while (lo + 1 <= hi) {
                    const ev = eig2x2(H[lo][lo], H[lo][lo+1], H[lo+1][lo], H[lo+1][lo+1]);
                    eigs.push(ev[0], ev[1]);
                    lo += 2;
                }
                if (lo === hi) eigs.push({re: H[lo][lo], im: 0});
                lo = hi + 1;
                break;
            }

            const sz = hi - lo + 1;

            if (sz === 1) {
                eigs.push({re: H[lo][lo], im: 0});
                break;
            }

            if (sz === 2) {
                const ev = eig2x2(H[lo][lo], H[lo][hi], H[hi][lo], H[hi][hi]);
                eigs.push(ev[0], ev[1]);
                break;
            }

            if (sz === 3) {
                // Direct cubic solver for 3x3 block
                const cubicEigs = solveCubic3x3(H, lo);
                eigs.push(...cubicEigs);
                break;
            }

            // sz >= 4: Francis double-shift step

            // Check bottom deflation: H[hi][hi-1] ~ 0?
            const s1 = Math.abs(H[hi][hi]) + Math.abs(H[hi - 1][hi - 1]);
            const tol1 = s1 === 0 ? eps : eps * s1;
            if (Math.abs(H[hi][hi - 1]) <= Math.max(tol1, eps)) {
                eigs.push({re: H[hi][hi], im: 0});
                hi--;
                iter = 0;
                continue;
            }

            // Check internal deflation
            let didSplit = false;
            for (let k = hi - 1; k > lo + 1; k--) {
                const sk = Math.abs(H[k][k]) + Math.abs(H[k - 1][k - 1]);
                const tok = sk === 0 ? eps : eps * sk;
                if (Math.abs(H[k][k - 1]) <= Math.max(tok, eps)) {
                    H[k][k - 1] = 0;
                    stk.push([lo, k - 1]);
                    lo = k;
                    iter = 0;
                    didSplit = true;
                    break;
                }
            }
            if (didSplit) continue;

            // Exceptional shift every 30 iterations
            if (iter % 30 === 0 && iter > 0) {
                const factor = 0.1 * (iter / 30);
                for (let i = lo; i <= hi; i++) {
                    H[i][i] += factor * (i - lo + 1);
                }
            }

            // Francis double-shift step
            francisDoubleShift(H, n, lo, hi);
        }
    }

    return eigs;
}

// Solve eigenvalues of 3x3 block H[lo..lo+2][lo..lo+2] directly
function solveCubic3x3(H, lo) {
    const a = H[lo][lo], b = H[lo][lo+1], c = H[lo][lo+2];
    const d = H[lo+1][lo], e = H[lo+1][lo+1], f = H[lo+1][lo+2];
    const g = H[lo+2][lo+1], h = H[lo+2][lo+2];
    // H[lo+2][lo] should be ~0 (Hessenberg)

    // Characteristic polynomial: λ³ - p*λ² + q*λ - r = 0
    const p = a + e + h;  // trace
    const q = a*e + a*h + e*h - b*d - f*g;  // sum of 2x2 principal minors
    const r = a*e*h - a*f*g - b*d*h + c*d*g;  // determinant

    return solveCubic(p, q, r);
}

// Solve λ³ - p*λ² + q*λ - r = 0
function solveCubic(p, q, r) {
    // Depressed cubic: t³ + α*t + β = 0, where λ = t + p/3
    const p3 = p / 3;
    const alpha = q - p * p / 3;
    const beta = -r + p * q / 3 - 2 * p * p * p / 27;

    const disc = beta * beta / 4 + alpha * alpha * alpha / 27;

    if (disc > 1e-30) {
        // One real root, two complex conjugate roots
        const sqrtDisc = Math.sqrt(disc);
        const u = cbrt(-beta / 2 + sqrtDisc);
        const v = cbrt(-beta / 2 - sqrtDisc);

        const t1 = u + v;
        const re = -(u + v) / 2;
        const im = Math.sqrt(3) / 2 * (u - v);

        return [
            {re: t1 + p3, im: 0},
            {re: re + p3, im: im},
            {re: re + p3, im: -im}
        ];
    } else if (disc < -1e-30) {
        // Three distinct real roots (casus irreducibilis)
        const m = 2 * Math.sqrt(-alpha / 3);
        const theta = Math.acos(3 * beta / (2 * alpha) * Math.sqrt(-3 / alpha)) / 3;
        return [
            {re: m * Math.cos(theta) + p3, im: 0},
            {re: m * Math.cos(theta - 2 * Math.PI / 3) + p3, im: 0},
            {re: m * Math.cos(theta - 4 * Math.PI / 3) + p3, im: 0}
        ];
    } else {
        // disc ≈ 0: all real, at least two equal
        if (Math.abs(beta) < 1e-30) {
            // Triple root
            return [
                {re: p3, im: 0},
                {re: p3, im: 0},
                {re: p3, im: 0}
            ];
        }
        const u = cbrt(-beta / 2);
        return [
            {re: 2 * u + p3, im: 0},
            {re: -u + p3, im: 0},
            {re: -u + p3, im: 0}
        ];
    }
}

function cbrt(x) {
    return x >= 0 ? Math.pow(x, 1/3) : -Math.pow(-x, 1/3);
}

function hessenberg(H, n) {
    for (let col = 0; col < n - 2; col++) {
        const m = n - col - 1;
        let norm = 0;
        for (let i = col + 1; i < n; i++) norm += H[i][col] * H[i][col];
        norm = Math.sqrt(norm);
        if (norm < 1e-300) continue;

        const v = [];
        for (let i = 0; i < m; i++) v[i] = H[col + 1 + i][col];
        if (v[0] >= 0) v[0] += norm; else v[0] -= norm;

        let vtv = 0;
        for (let i = 0; i < m; i++) vtv += v[i] * v[i];
        const beta = 2 / vtv;

        for (let j = 0; j < n; j++) {
            let dot = 0;
            for (let k = 0; k < m; k++) dot += v[k] * H[col + 1 + k][j];
            dot *= beta;
            for (let k = 0; k < m; k++) H[col + 1 + k][j] -= v[k] * dot;
        }

        for (let i = 0; i < n; i++) {
            let dot = 0;
            for (let k = 0; k < m; k++) dot += H[i][col + 1 + k] * v[k];
            dot *= beta;
            for (let k = 0; k < m; k++) H[i][col + 1 + k] -= dot * v[k];
        }
    }
}

function francisDoubleShift(H, n, lo, hi) {
    const a = H[hi - 1][hi - 1], b = H[hi - 1][hi];
    const c = H[hi][hi - 1], d = H[hi][hi];
    const s = a + d;
    const t = a * d - b * c;

    let x = H[lo][lo] * H[lo][lo] + H[lo][lo + 1] * H[lo + 1][lo] - s * H[lo][lo] + t;
    let y = H[lo + 1][lo] * (H[lo][lo] + H[lo + 1][lo + 1] - s);
    let z = (lo + 2 <= hi) ? H[lo + 2][lo + 1] * H[lo + 1][lo] : 0;

    for (let k = lo; k <= hi - 2; k++) {
        let v0, v1, v2, beta;

        if (k === lo) {
            const r = buildReflect3(x, y, z);
            v0 = r[0]; v1 = r[1]; v2 = r[2]; beta = r[3];
        } else {
            const a1 = H[k][k - 1];
            const a2 = H[k + 1][k - 1];
            const a3 = (k + 2 < n) ? H[k + 2][k - 1] : 0;
            const r = buildReflect3(a1, a2, a3);
            v0 = r[0]; v1 = r[1]; v2 = r[2]; beta = r[3];
        }

        if (beta === 0) continue;

        const colStart = Math.max(0, k - 1);
        for (let j = colStart; j < n; j++) {
            const h0 = H[k][j], h1 = H[k + 1][j], h2 = H[k + 2][j];
            const dot = v0 * h0 + v1 * h1 + v2 * h2;
            const w = beta * dot;
            H[k][j] -= v0 * w;
            H[k + 1][j] -= v1 * w;
            H[k + 2][j] -= v2 * w;
        }

        const rowEnd = Math.min(k + 3, hi);
        for (let i = 0; i <= rowEnd; i++) {
            const h0 = H[i][k], h1 = H[i][k + 1], h2 = H[i][k + 2];
            const dot = v0 * h0 + v1 * h1 + v2 * h2;
            const w = beta * dot;
            H[i][k] -= v0 * w;
            H[i][k + 1] -= v1 * w;
            H[i][k + 2] -= v2 * w;
        }
    }

    // Cleanup: zero out H[hi][hi-2] using 2x2 Givens
    if (hi - lo >= 3) {
        const a1 = H[hi - 1][hi - 2];
        const a2 = H[hi][hi - 2];
        if (Math.abs(a2) > 1e-300) {
            const r = Math.hypot(a1, a2);
            const cs = a1 / r;
            const sn = a2 / r;

            for (let j = hi - 2; j < n; j++) {
                const h0 = H[hi - 1][j], h1 = H[hi][j];
                H[hi - 1][j] = cs * h0 + sn * h1;
                H[hi][j] = -sn * h0 + cs * h1;
            }

            for (let i = 0; i <= hi; i++) {
                const h0 = H[i][hi - 1], h1 = H[i][hi];
                H[i][hi - 1] = cs * h0 + sn * h1;
                H[i][hi] = -sn * h0 + cs * h1;
            }

            H[hi][hi - 2] = 0;
        }
    }
}

function buildReflect3(a, b, c) {
    const norm = Math.sqrt(a * a + b * b + c * c);
    if (norm < 1e-300) return [0, 0, 0, 0];

    let v0;
    if (a >= 0) v0 = a + norm;
    else v0 = a - norm;
    const v1 = b, v2 = c;

    const sqSum = v0 * v0 + v1 * v1 + v2 * v2;
    if (sqSum < 1e-300) return [0, 0, 0, 0];

    return [v0, v1, v2, 2.0 / sqSum];
}

function eig2x2(a, b, c, d) {
    const tr = a + d, det = a * d - b * c, disc = tr * tr - 4 * det;
    if (disc >= 0) {
        const sq = Math.sqrt(disc);
        const q = tr >= 0 ? (tr + sq) / 2 : (tr - sq) / 2;
        return [{re: q, im: 0}, {re: q === 0 ? 0 : det / q, im: 0}];
    }
    const sq = Math.sqrt(-disc);
    return [{re: tr / 2, im: sq / 2}, {re: tr / 2, im: -sq / 2}];
}

// ===== TESTS =====
function fmt(e) {
    if (Math.abs(e.im) < 1e-6) return parseFloat(e.re.toFixed(8)) + '';
    return parseFloat(e.re.toFixed(6)) + (e.im > 0 ? ' + ' : ' - ') + parseFloat(Math.abs(e.im).toFixed(6)) + 'i';
}
function se(a) { return a.slice().sort((a, b) => Math.abs(a.re - b.re) > 1e-4 ? a.re - b.re : a.im - b.im); }
function test(name, m, ex, tol) {
    tol = tol || 1e-4;
    try {
        const g = se(eigenvalues(m)), e = se(ex.map(x => typeof x === 'number' ? {re: x, im: 0} : x));
        if (g.length !== e.length) { console.log('FAIL ' + name + ': got ' + g.length + ', expected ' + e.length); return; }
        let mx = 0; for (let i = 0; i < g.length; i++) mx = Math.max(mx, Math.hypot(g[i].re - e[i].re, g[i].im - e[i].im));
        console.log((mx < tol ? 'PASS' : 'FAIL') + ' ' + name + ': [' + g.map(fmt).join(', ') + '] err=' + mx.toExponential(2));
    } catch (e) { console.log('ERR ' + name + ': ' + e.message); }
}

test("2x2 real", [[1, 4], [1, 1]], [-1, 3]);
test("2x2 complex", [[0, -1], [1, 0]], [{re: 0, im: 1}, {re: 0, im: -1}]);
test("diag(1,2,3)", [[1, 0, 0], [0, 2, 0], [0, 0, 3]], [1, 2, 3]);
test("companion 3", [[0, 1, 0], [0, 0, 1], [6, -11, 6]], [1, 2, 3]);
test("complex+real", [[0, -1, 0], [1, 0, 0], [0, 0, 5]], [{re: 0, im: 1}, {re: 0, im: -1}, 5]);
test("4x4 1234", [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [-24, 50, -35, 10]], [1, 2, 3, 4]);
test("4x4 complex", [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [-12, 22, -18, 7]], [{re: 1, im: 1}, {re: 1, im: -1}, 2, 3]);
test("singular", [[1, 2, 3], [4, 5, 6], [7, 8, 9]], [-1.1168, 0, 16.1168]);
// Additional tests
test("5x5 I", [[1,0,0,0,0],[0,1,0,0,0],[0,0,1,0,0],[0,0,0,1,0],[0,0,0,0,1]], [1,1,1,1,1]);
// Correct 5x5 companion: last row computed from symmetric polynomials
test("5x5 companion 1..5", (() => {
    const n = 5;
    const m = Array.from({length:n}, (_,i) => Array.from({length:n}, (_,j) => i===n-1 ? 0 : (j===i+1?1:0)));
    const roots = [1,2,3,4,5];
    const e = new Array(n+1).fill(0); e[0] = 1;
    for (const r of roots) { for (let k=n; k>=1; k--) e[k] = e[k] - r*e[k-1]; }
    for (let j=0; j<n; j++) m[n-1][j] = -e[n-j]/e[0];
    return m;
})(), [1,2,3,4,5]);
// cube roots of unity: eigenvalues of [[0,0,1],[1,0,0],[0,1,0]]
test("complex cube roots", [[0,0,1],[1,0,0],[0,1,0]], [{re:-0.5,im:Math.sqrt(3)/2},{re:-0.5,im:-Math.sqrt(3)/2},1]);
test("block diag", [[2,0,1],[0,3,0],[1,0,2]], [1,3,3]);
// 10x10 companion with eigenvalues 1..10 (ill-conditioned, looser tolerance)
test("10x10 companion 1..10", (() => {
    const n = 10;
    const m = Array.from({length:n}, (_,i) => Array.from({length:n}, (_,j) => i===n-1 ? 0 : (j===i+1?1:0)));
    const roots = [1,2,3,4,5,6,7,8,9,10];
    const e = new Array(n+1).fill(0); e[0] = 1;
    for (const r of roots) { for (let k=n; k>=1; k--) e[k] = e[k] - r*e[k-1]; }
    for (let j=0; j<n; j++) m[n-1][j] = -e[n-j]/e[0];
    return m;
})(), [1,2,3,4,5,6,7,8,9,10], 1e-2);
// 8x8 companion with eigenvalues 1..8
test("8x8 companion 1..8", (() => {
    const n = 8;
    const m = Array.from({length:n}, (_,i) => Array.from({length:n}, (_,j) => i===n-1 ? 0 : (j===i+1?1:0)));
    const roots = [1,2,3,4,5,6,7,8];
    const e = new Array(n+1).fill(0); e[0] = 1;
    for (const r of roots) { for (let k=n; k>=1; k--) e[k] = e[k] - r*e[k-1]; }
    for (let j=0; j<n; j++) m[n-1][j] = -e[n-j]/e[0];
    return m;
})(), [1,2,3,4,5,6,7,8]);
