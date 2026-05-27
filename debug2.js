const H = [[0,1,0],[0,0,1],[6,-11,6]];
const n = 3, lo = 0, hi = 2;

console.log("Initial H:");
H.forEach(r => console.log(r.map(v => v.toFixed(4).padStart(10)).join('')));

const a = H[hi-1][hi-1], b = H[hi-1][hi], c = H[hi][hi-1], d = H[hi][hi];
const tr = a + d, det = a*d - b*c;
console.log(`\ntr=${tr}, det=${det}`);

const x = H[lo][lo]**2 + H[lo][lo+1]*H[lo+1][lo] - tr*H[lo][lo] + det;
const y = H[lo+1][lo] * (H[lo][lo] + H[lo+1][lo+1] - tr);
const z = (lo+2<=hi) ? H[lo+2][lo+1]*H[lo+1][lo] : 0;
console.log(`x=${x}, y=${y}, z=${z}`);

const r = Math.sqrt(x*x+y*y+z*z);
let v0 = x; if (v0 > 0) v0 += r; else v0 -= r;
const vy_ = y/v0, vz_ = z/v0;
const vtv = 1+vy_*vy_+vz_*vz_, beta = 2/vtv;
console.log(`r=${r}, v0=${v0}, vy_=${vy_}, vz_=${vz_}, beta=${beta}`);

// Left application (j starts at 0)
console.log("\n--- LEFT application (j from 0) ---");
for (let j = 0; j < n; j++) {
    const dot = H[0][j] + vy_*H[1][j] + vz_*H[2][j];
    const w = beta*dot;
    console.log(`  j=${j}: dot=${dot.toFixed(6)}, w=${w.toFixed(6)}`);
    console.log(`    H[0][${j}]: ${H[0][j]} -> ${H[0][j]-w}`);
    console.log(`    H[1][${j}]: ${H[1][j]} -> ${H[1][j]-vy_*w}`);
    console.log(`    H[2][${j}]: ${H[2][j]} -> ${H[2][j]-vz_*w}`);
    H[0][j] -= w; H[1][j] -= vy_*w; H[2][j] -= vz_*w;
}

console.log("\nAfter LEFT:");
H.forEach(r => console.log(r.map(v => v.toFixed(6).padStart(12)).join('')));

// Right application
console.log("\n--- RIGHT application (i from 0 to min(3,2)=2) ---");
const iEnd = Math.min(lo+3, hi);
for (let i = 0; i <= iEnd; i++) {
    const dot = H[i][lo] + vy_*H[i][lo+1] + vz_*H[i][lo+2];
    const w = beta*dot;
    console.log(`  i=${i}: dot=${dot.toFixed(6)}, w=${w.toFixed(6)}`);
    console.log(`    H[${i}][0]: ${H[i][0].toFixed(6)} -> ${(H[i][0]-w).toFixed(6)}`);
    console.log(`    H[${i}][1]: ${H[i][1].toFixed(6)} -> ${(H[i][1]-vy_*w).toFixed(6)}`);
    console.log(`    H[${i}][2]: ${H[i][2].toFixed(6)} -> ${(H[i][2]-vz_*w).toFixed(6)}`);
    H[i][0] -= w; H[i][1] -= vy_*w; H[i][2] -= vz_*w;
}

console.log("\nAfter RIGHT:");
H.forEach(r => console.log(r.map(v => v.toFixed(6).padStart(12)).join('')));
console.log(`\nH[2][1] = ${H[2][1]}`);
