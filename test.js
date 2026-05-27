// Correct eigenvalue algorithm: explicit double-shift QR with Givens rotations
function computeEigenvalues(A, n) {
    if (n === 1) return [{ re: A[0][0], im: 0 }];
    const H = A.map(row => row.slice());
    hessenberg(H, n);
    return qrIteration(H, n);
}

function hessenberg(H, n) {
    for (let col = 0; col < n - 2; col++) {
        const sz = n - col - 1;
        const v = new Float64Array(sz);
        let sigma = 0;
        for (let i = 0; i < sz; i++) { v[i] = H[col+1+i][col]; sigma += v[i]*v[i]; }
        if (sigma < 1e-300) continue;
        const norm = Math.sqrt(sigma);
        if (v[0] > 0) v[0] += norm; else v[0] -= norm;
        let vtv = 0;
        for (let i = 0; i < sz; i++) vtv += v[i]*v[i];
        const beta = 2 / vtv;
        for (let j = 0; j < n; j++) {
            let dot = 0;
            for (let k = 0; k < sz; k++) dot += v[k] * H[col+1+k][j];
            dot *= beta;
            for (let k = 0; k < sz; k++) H[col+1+k][j] -= v[k] * dot;
        }
        for (let i = 0; i < n; i++) {
            let dot = 0;
            for (let k = 0; k < sz; k++) dot += H[i][col+1+k] * v[k];
            dot *= beta;
            for (let k = 0; k < sz; k++) H[i][col+1+k] -= dot * v[k];
        }
    }
}

// Multiply two n×n matrices
function matMul(A, B, n) {
    const C = [];
    for (let i = 0; i < n; i++) {
        C[i] = new Float64Array(n);
        for (let j = 0; j < n; j++) {
            let s = 0;
            for (let k = 0; k < n; k++) s += A[i][k] * B[k][j];
            C[i][j] = s;
        }
    }
    return C;
}

function qrIteration(H, n) {
    const eigs = [];
    const EPS = 2.22e-16;
    // Process blocks using a stack
    const blocks = [[0, n - 1]];

    while (blocks.length > 0) {
        let [lo, hi] = blocks.pop();
        let iter = 0;
        const maxIter = 100 * (hi - lo + 1);
        const sz = hi - lo + 1;

        while (lo <= hi) {
            if (++iter > maxIter) throw new Error('QR did not converge');

            // Check for zero subdiagonal -> split
            let splitFound = false;
            for (let k = lo + 1; k <= hi; k++) {
                const t = Math.abs(H[k-1][k-1]) + Math.abs(H[k][k]);
                const tol = t === 0 ? EPS : EPS * t;
                if (Math.abs(H[k][k-1]) <= tol) {
                    H[k][k-1] = 0;
                    if (k <= hi) blocks.push([k, hi]);
                    hi = k - 1;
                    splitFound = true;
                    iter = 0;
                    break;
                }
            }
            if (splitFound) continue;

            // 1x1 block
            if (lo === hi) {
                eigs.push({ re: H[lo][lo], im: 0 });
                break;
            }
            // 2x2 block
            if (lo + 1 === hi) {
                const evs = eig2x2(H[lo][lo], H[lo][hi], H[hi][lo], H[hi][hi]);
                eigs.push(evs[0], evs[1]);
                break;
            }

            // Francis double-shift step (explicit)
            // 1. Compute shifts from trailing 2x2
            const a = H[hi-1][hi-1], b = H[hi-1][hi];
            const c = H[hi][hi-1], d = H[hi][hi];
            const tr = a + d, det = a * d - b * c;

            // 2. Compute M = H_sub^2 - tr*H_sub + det*I (only the active block)
            // Extract the active block
            const Hs = [];
            for (let i = lo; i <= hi; i++) {
                Hs[i - lo] = new Float64Array(sz);
                for (let j = lo; j <= hi; j++) Hs[i-lo][j-lo] = H[i][j];
            }

            // Hs^2
            const Hs2 = matMul(Hs, Hs, sz);

            // M = Hs^2 - tr*Hs + det*I
            const M = [];
            for (let i = 0; i < sz; i++) {
                M[i] = new Float64Array(sz);
                for (let j = 0; j < sz; j++) {
                    M[i][j] = Hs2[i][j] - tr * Hs[i][j];
                }
                M[i][i] += det;
            }

            // 3. QR decomposition of M using Givens rotations
            const rotations = [];
            for (let k = 0; k < sz - 1; k++) {
                // Zero out M[k+1][k]
                const alpha = M[k][k], beta_g = M[k+1][k];
                if (Math.abs(beta_g) < 1e-300) {
                    rotations.push({ k, c: 1, s: 0 });
                    continue;
                }
                const r = Math.hypot(alpha, beta_g);
                const cs = alpha / r, sn = beta_g / r;
                rotations.push({ k, c: cs, s: sn });

                // Apply G from left to M (rows k and k+1)
                for (let j = k; j < sz; j++) {
                    const t1 = M[k][j], t2 = M[k+1][j];
                    M[k][j] = cs * t1 + sn * t2;
                    M[k+1][j] = -sn * t1 + cs * t2;
                }
            }

            // 4. Apply same rotations to H_sub from left: H_sub <- G * H_sub
            for (const rot of rotations) {
                const { k, c: cs, s: sn } = rot;
                for (let j = 0; j < sz; j++) {
                    const t1 = Hs[k][j], t2 = Hs[k+1][j];
                    Hs[k][j] = cs * t1 + sn * t2;
                    Hs[k+1][j] = -sn * t1 + cs * t2;
                }
            }

            // 5. Apply rotations from right: H_sub <- H_sub * G^T
            for (const rot of rotations) {
                const { k, c: cs, s: sn } = rot;
                for (let i = 0; i < sz; i++) {
                    const t1 = Hs[i][k], t2 = Hs[i][k+1];
                    Hs[i][k] = cs * t1 + sn * t2;
                    Hs[i][k+1] = -sn * t1 + cs * t2;
                }
            }

            // 6. Write H_sub back to H
            for (let i = lo; i <= hi; i++)
                for (let j = lo; j <= hi; j++)
                    H[i][j] = Hs[i-lo][j-lo];
        }
    }
    return eigs;
}

function eig2x2(a, b, c, d) {
    const tr = a + d, det = a*d - b*c, disc = tr*tr - 4*det;
    if (disc >= 0) {
        const sq = Math.sqrt(disc), q = (tr >= 0) ? (tr+sq)*0.5 : (tr-sq)*0.5;
        return [{re:q,im:0}, {re:q===0?0:det/q,im:0}];
    } else {
        const sq = Math.sqrt(-disc);
        return [{re:tr/2,im:sq/2}, {re:tr/2,im:-sq/2}];
    }
}

function fmt(ev) {
    if (Math.abs(ev.im) < 1e-6) return ev.re.toFixed(6).replace(/\.?0+$/,'');
    return ev.re.toFixed(4).replace(/\.?0+$/,'') + (ev.im>0?' + ':' - ') + Math.abs(ev.im).toFixed(4).replace(/\.?0+$/,'') + 'i';
}
function sortEigs(e) { return e.slice().sort((a,b) => Math.abs(a.re-b.re)>1e-4?a.re-b.re:a.im-b.im); }
function test(name, matrix, expected) {
    try {
        const eigs = sortEigs(computeEigenvalues(matrix, matrix.length));
        const exp = sortEigs(expected.map(e => typeof e==='number'?{re:e,im:0}:e));
        let maxErr = 0;
        for (let i = 0; i < eigs.length; i++)
            maxErr = Math.max(maxErr, Math.sqrt((eigs[i].re-exp[i].re)**2+(eigs[i].im-exp[i].im)**2));
        console.log(`${name}: [${eigs.map(fmt).join(', ')}] err=${maxErr.toExponential(2)} ${maxErr<1e-4?'PASS':'FAIL'}`);
    } catch(e) { console.log(`${name}: ERROR - ${e.message}`); }
}

test("1. 2x2 real", [[1,4],[1,1]], [-1, 3]);
test("2. 2x2 complex", [[0,-1],[1,0]], [{re:0,im:-1},{re:0,im:1}]);
test("3. diag(1,2,3)", [[1,0,0],[0,2,0],[0,0,3]], [1,2,3]);
test("4. block", [[2,0,1],[0,3,0],[1,0,2]], [1,3,3]);
test("5. companion 3x3", [[0,1,0],[0,0,1],[6,-11,6]], [1,2,3]);
test("6. complex+real", [[0,-1,0],[1,0,0],[0,0,5]], [{re:0,im:-1},{re:0,im:1},5]);
test("7. 4x4 real", [[0,1,0,0],[0,0,1,0],[0,0,0,1],[-24,50,-35,10]], [1,2,3,4]);
test("8. 4x4 complex", [[0,1,0,0],[0,0,1,0],[0,0,0,1],[-12,22,-18,7]], [{re:1,im:-1},{re:1,im:1},2,3]);
test("9. 5x5 I", [[1,0,0,0,0],[0,1,0,0,0],[0,0,1,0,0],[0,0,0,1,0],[0,0,0,0,1]], [1,1,1,1,1]);
test("10. singular", [[1,2,3],[4,5,6],[7,8,9]], [-1.1168,0,16.1168]);
test("11. 5x5 companion", [[0,1,0,0,0],[0,0,1,0,0],[0,0,0,1,0],[0,0,0,0,1],[-120,274,-225,85,-15]], [1,2,3,4,5]);
test("12. complex roots", [[0,0,1],[1,0,-1],[0,1,0]], [{re:-0.5,im:Math.sqrt(3)/2},{re:-0.5,im:-Math.sqrt(3)/2},1]);
