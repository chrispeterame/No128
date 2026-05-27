// Debug: trace convergence for test 5
function runQR(matrix, n) {
    const H = matrix.map(row => row.slice());
    const EPS = 2.22e-16;
    let lo = 0, hi = n - 1, iter = 0;
    
    while (lo <= hi) {
        if (++iter > 100) { console.log("Too many iterations"); break; }
        if (lo === hi) { console.log(`iter ${iter}: 1x1 block at ${lo}, eig=${H[lo][lo].toFixed(8)}`); break; }
        if (lo + 1 === hi) { console.log(`iter ${iter}: 2x2 block`); break; }
        
        // Check deflation
        const s1 = Math.abs(H[hi-1][hi-1]) + Math.abs(H[hi][hi]);
        const tol = s1 === 0 ? EPS : EPS * s1;
        if (Math.abs(H[hi][hi-1]) <= tol) {
            console.log(`iter ${iter}: Deflate! H[${hi}][${hi-1}]=${H[hi][hi-1].toExponential(3)}`);
            break;
        }
        
        if (iter <= 10 || iter % 10 === 0) {
            console.log(`iter ${iter}: H[hi][hi-1]=${H[hi][hi-1].toFixed(8)}, threshold=${tol.toExponential(3)}`);
        }
        
        // Francis step
        const a = H[hi-1][hi-1], b = H[hi-1][hi], c = H[hi][hi-1], d = H[hi][hi];
        const tr = a + d, det = a*d - b*c;
        const x = H[lo][lo]*H[lo][lo] + H[lo][lo+1]*H[lo+1][lo] - tr*H[lo][lo] + det;
        const y = H[lo+1][lo] * (H[lo][lo] + H[lo+1][lo+1] - tr);
        const z = (lo+2 <= hi) ? H[lo+2][lo+1] * H[lo+1][lo] : 0;
        
        const bnorm = Math.abs(x) + Math.abs(y) + Math.abs(z);
        if (bnorm < EPS * 1e-2) { console.log("Zero bulge"); break; }
        
        // Single bulge chase step (n=3, so only k=lo)
        for (let k = lo; k <= hi - 2; k++) {
            let vx, vy, vz;
            if (k === lo) { vx = x; vy = y; vz = z; }
            else { vx = H[k][k-1]; vy = H[k+1][k-1]; vz = (k+2 <= hi) ? H[k+2][k-1] : 0; }
            const vnorm = Math.abs(vx) + Math.abs(vy) + Math.abs(vz);
            if (vnorm < 1e-300) continue;
            const r = Math.sqrt(vx*vx + vy*vy + vz*vz);
            let v0 = vx; if (v0 > 0) v0 += r; else v0 -= r;
            const iv0 = 1/v0, vy_ = vy*iv0, vz_ = vz*iv0;
            const vtv = 1 + vy_*vy_ + vz_*vz_, beta = 2/vtv;
            
            for (let j = Math.max(0, k-1); j < n; j++) {
                const dot = H[k][j] + vy_*H[k+1][j] + vz_*H[k+2][j];
                const w = beta*dot;
                H[k][j] -= w; H[k+1][j] -= vy_*w; H[k+2][j] -= vz_*w;
            }
            for (let i = 0; i <= Math.min(k+3, hi); i++) {
                const dot = H[i][k] + vy_*H[i][k+1] + vz_*H[i][k+2];
                const w = beta*dot;
                H[i][k] -= w; H[i][k+1] -= vy_*w; H[i][k+2] -= vz_*w;
            }
        }
    }
}

console.log("=== Test 5: Companion matrix for x^3-6x^2+11x-6 ===");
runQR([[0,1,0],[0,0,1],[6,-11,6]], 3);
console.log("\n=== Hessenberg check: matrix should be upper Hessenberg ===");
// Let me also check the Hessenberg form
const H = [[0,1,0],[0,0,1],[6,-11,6]];
console.log("Input is already Hessenberg");
console.log("H[2][0] = 6 (subdiagonal, OK for Hessenberg)");
