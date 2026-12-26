/**
 * Browser-side Dimensional Rothermel (1972) SH7 + Osher-Sethian Level-Set PDE
 * + Alexander (1985) Ellipse + Albini (1979) 3D Spotting Engine.
 * Identical governing equations to Fire/physics_sim/rothermel_solver.py.
 */

const KG_M2_PER_LB_FT2 = 4.882427636;
const M_PER_FT = 0.3048;
const KW_M2_PER_BTU_FT2_MIN = 0.189271;
const MS_TO_FT_MIN = 196.850394;
const MPH_TO_MS = 0.44704;

// USFS Scott & Burgan SH7 (Very High Load Dry Climate Shrub)
const SH7 = {
  code: "SH7",
  w0: 0.455,
  depth: 6.0,
  sav: 750.0,
  mx: 0.15,
  heat: 8000.0,
  rhoP: 32.0,
  st: 0.0555,
  se: 0.01,
  waf: 0.45,
};

export class LiveWildfireEngine {
  constructor(sceneOrTerrain, meta = null) {
    const terrainData = sceneOrTerrain.terrain || sceneOrTerrain;
    const m = sceneOrTerrain.meta || meta || {};
    this.n = terrainData.size || m.size || 64;
    this.dx = terrainData.cell_size_m || m.cell_size_m || 250.0;
    this.nn = this.n * this.n;
    this.elev = Float32Array.from(terrainData.elevation_m);

    // Precompute central terrain gradients (slopeR, slopeC)
    this.slopeR = new Float32Array(this.nn);
    this.slopeC = new Float32Array(this.nn);
    for (let r = 0; r < this.n; r++) {
      const rm = Math.max(0, r - 1);
      const rp = Math.min(this.n - 1, r + 1);
      const drSpan = Math.max(1, rp - rm) * this.dx;
      for (let c = 0; c < this.n; c++) {
        const cm = Math.max(0, c - 1);
        const cp = Math.min(this.n - 1, c + 1);
        const dcSpan = Math.max(1, cp - cm) * this.dx;
        const idx = r * this.n + c;
        this.slopeR[idx] = (this.elev[rp * this.n + c] - this.elev[rm * this.n + c]) / drSpan;
        this.slopeC[idx] = (this.elev[r * this.n + cp] - this.elev[r * this.n + cm]) / dcSpan;
      }
    }

    // WUI value weights (normalized)
    this.wuiMask = new Uint8Array(this.nn);
    this.wuiVal = new Float32Array(this.nn);
    const wuiCount = Math.max(1, terrainData.wui_cells.length);
    for (const [r, c] of terrainData.wui_cells) {
      const idx = r * this.n + c;
      this.wuiMask[idx] = 1;
      this.wuiVal[idx] = 1.0 / wuiCount;
    }

    // Live adjustable boundary/initial parameters
    this.windMph = 55.0;
    this.windDeg = 225.0; // 225 deg = blowing toward SW (+r, -c)
    this.moisture = 0.068;
    this.enableSpotting = true;

    this.phi = new Float32Array(this.nn);
    this.state = new Uint8Array(this.nn);
    this.fuel = new Float32Array(this.nn);
    this.initFuel = new Float32Array(this.nn);
    this.firebreak = new Uint8Array(this.nn);
    this.burned = new Uint8Array(this.nn);
    this.tempK = new Float32Array(this.nn);

    this.rosHead = new Float32Array(this.nn);
    this.byram = new Float32Array(this.nn);
    this.headUr = new Float32Array(this.nn);
    this.headUc = new Float32Array(this.nn);
    this.lwRatio = new Float32Array(this.nn);

    this.embers = [];
    this.smoke = [];
    this.prevGoes = new Float32Array(64);
    this.timeMin = 0;
    this.stepIdx = 0;

    this.reset(true);
  }

  setParams({ windMph, windDeg, moisture, enableSpotting }) {
    if (windMph !== undefined) this.windMph = Number(windMph);
    if (windDeg !== undefined) this.windDeg = Number(windDeg);
    if (moisture !== undefined) this.moisture = Number(moisture);
    if (enableSpotting !== undefined) this.enableSpotting = Boolean(enableSpotting);
  }

  reset(defaultIgnition = true) {
    this.phi.fill(1e4);
    this.state.fill(0);
    this.firebreak.fill(0);
    this.burned.fill(0);
    this.tempK.fill(295.0);
    this.embers = [];
    this.smoke = [];
    this.prevGoes.fill(0);
    this.timeMin = 0;
    this.stepIdx = 0;

    for (let i = 0; i < this.nn; i++) {
      const f = this.wuiMask[i] ? 0.85 : 2.22;
      this.initFuel[i] = f;
      this.fuel[i] = f;
    }

    if (defaultIgnition) {
      this.igniteAt(Math.floor(0.18 * this.n), Math.floor(0.72 * this.n), 320.0);
    }
  }

  igniteAt(r, c, radiusM = 340.0) {
    const ri = Math.max(0, Math.min(this.n - 1, Math.round(r)));
    const ci = Math.max(0, Math.min(this.n - 1, Math.round(c)));
    if (this.firebreak[ri * this.n + ci]) return;

    for (let rr = 0; rr < this.n; rr++) {
      for (let cc = 0; cc < this.n; cc++) {
        const idx = rr * this.n + cc;
        if (this.firebreak[idx]) continue;
        const d = Math.hypot((rr - ri) * this.dx, (cc - ci) * this.dx) - radiusM;
        if (d < this.phi[idx]) this.phi[idx] = d;
        if (d <= 0 && !this.burned[idx]) {
          this.burned[idx] = 1;
          this.state[idx] = 2;
          this.tempK[idx] = 1020.0;
        }
      }
    }
  }

  paintFirebreak(r, c, radiusCells = 1) {
    const rc = Math.round(r);
    const cc = Math.round(c);
    for (let dr = -radiusCells; dr <= radiusCells; dr++) {
      for (let dc = -radiusCells; dc <= radiusCells; dc++) {
        const rr = rc + dr;
        const cc2 = cc + dc;
        if (rr < 0 || rr >= this.n || cc2 < 0 || cc2 >= this.n) continue;
        const idx = rr * this.n + cc2;
        if (this.state[idx] === 2) continue; // Cannot bulldoze active flame
        this.firebreak[idx] = 1;
        this.fuel[idx] = 0.0;
        this.tempK[idx] = 295.0;
        this.state[idx] = 5;
      }
    }
  }

  _windVec() {
    // 0 deg = North (-r, 0), 90 deg = East (0, +c), 180 deg = South (+r, 0), 225 deg = SW (+0.707, -0.707)
    const rad = (this.windDeg * Math.PI) / 180.0;
    const dr = -Math.cos(rad);
    const dc = Math.sin(rad);
    return { dr, dc };
  }

  _computeRothermelFields() {
    const { dr: wur, dc: wuc } = this._windVec();
    const uMidMs = Math.max(0, this.windMph) * MPH_TO_MS * SH7.waf;
    const uFtMin = uMidMs * MS_TO_FT_MIN;
    const sigma = SH7.sav;
    const sigma15 = Math.pow(sigma, 1.5);
    const gammaMax = sigma15 / (495.0 + 0.0594 * sigma15);
    const aExp = 133.0 * Math.pow(sigma, -0.7913);
    const betaOp = 3.348 * Math.pow(sigma, -0.8189);
    const xiDenom = 192.0 + 0.2595 * sigma;
    const eps = Math.exp(-138.0 / sigma);
    const etaS = Math.min(1.0, 0.174 * Math.pow(SH7.se, -0.19));
    const cCoef = 7.47 * Math.exp(-0.133 * Math.pow(sigma, 0.55));
    const bExp = 0.02526 * Math.pow(sigma, 0.54);
    const eExp = 0.715 * Math.exp(-3.59e-4 * sigma);
    const resMin = 384.0 / sigma;

    let maxRos = 0;
    let maxByram = 0;

    for (let i = 0; i < this.nn; i++) {
      const mf = this.wuiMask[i] ? Math.max(this.moisture, 0.09) : this.moisture;
      const w0 = this.initFuel[i] / KG_M2_PER_LB_FT2;
      if (this.firebreak[i] || this.fuel[i] <= 0.05 || mf >= SH7.mx || w0 <= 1e-4) {
        this.rosHead[i] = 0;
        this.byram[i] = 0;
        this.headUr[i] = wur;
        this.headUc[i] = wuc;
        this.lwRatio[i] = 1.0;
        continue;
      }

      const rhoB = w0 / SH7.depth;
      const beta = Math.min(0.5, Math.max(1e-5, rhoB / SH7.rhoP));
      const betaRatio = Math.min(20.0, Math.max(1e-3, beta / betaOp));
      const gammaPrime = gammaMax * Math.pow(betaRatio, aExp) * Math.exp(aExp * (1.0 - betaRatio));
      const wn = w0 * (1.0 - SH7.st);
      const rm = Math.min(1.0, mf / SH7.mx);
      const etaM = Math.max(0.0, 1.0 - 2.59 * rm + 5.11 * rm * rm - 3.52 * rm * rm * rm);
      const irBtu = gammaPrime * wn * SH7.heat * etaM * etaS;
      const irKw = irBtu * KW_M2_PER_BTU_FT2_MIN;

      const xi = Math.exp((0.792 + 0.681 * Math.sqrt(sigma)) * (beta + 0.1)) / xiDenom;
      const qIg = 250.0 + 1116.0 * mf;
      const r0Ft = (irBtu * xi) / Math.max(1e-6, rhoB * eps * qIg);
      const r0Si = r0Ft * M_PER_FT;

      let phiW = 0;
      if (uFtMin > 0 && irBtu > 0) {
        const uEff = Math.min(uFtMin, 0.9 * irBtu);
        phiW = cCoef * Math.pow(uEff, bExp) * Math.pow(betaRatio, -eExp);
      }

      const sr = this.slopeR[i];
      const sc = this.slopeC[i];
      const sMag = Math.hypot(sr, sc);
      const sur = sMag > 1e-6 ? sr / sMag : 0;
      const suc = sMag > 1e-6 ? sc / sMag : 0;
      const phiS = 5.275 * Math.pow(beta, -0.3) * sMag * sMag;

      const vr = phiW * wur + phiS * sur;
      const vc = phiW * wuc + phiS * suc;
      const phiEff = Math.hypot(vr, vc);

      this.headUr[i] = phiEff > 1e-6 ? vr / phiEff : wur;
      this.headUc[i] = phiEff > 1e-6 ? vc / phiEff : wuc;

      const rHead = r0Si * (1.0 + phiEff);
      const ib = (irKw * resMin * rHead) / 60.0;
      this.rosHead[i] = rHead;
      this.byram[i] = ib;
      if (rHead > maxRos) maxRos = rHead;
      if (ib > maxByram) maxByram = ib;

      const denomW = Math.max(1e-6, cCoef * Math.pow(betaRatio, -eExp));
      const uEqFt = phiEff > 1e-5 ? Math.pow(phiEff / denomW, 1.0 / bExp) : 0;
      const uEqMs = Math.min(20.0, uEqFt / MS_TO_FT_MIN);
      const lw = 0.936 * Math.exp(0.2566 * uEqMs) + 0.461 * Math.exp(-0.1548 * uEqMs) - 0.397;
      this.lwRatio[i] = Math.min(8.0, Math.max(1.0, lw));
    }

    return { maxRos, maxByram, resMin, wur, wuc };
  }

  _stepLevelSet(dtMin, maxRos) {
    if (maxRos <= 1e-6) return;
    const n = this.n;
    const dx = this.dx;
    const invDx = 1.0 / dx;
    const cflDt = (0.32 * dx) / maxRos;
    const nSub = Math.min(180, Math.max(1, Math.ceil(dtMin / cflDt)));
    const subDt = dtMin / nSub;

    for (let s = 0; s < nSub; s++) {
      const phiNext = new Float32Array(this.phi);
      for (let r = 0; r < n; r++) {
        const rm = Math.max(0, r - 1);
        const rp = Math.min(n - 1, r + 1);
        for (let c = 0; c < n; c++) {
          const i = r * n + c;
          if (this.firebreak[i] || this.rosHead[i] <= 1e-6) continue;
          const cm = Math.max(0, c - 1);
          const cp = Math.min(n - 1, c + 1);

          const pC = this.phi[i];
          const pL = this.phi[r * n + cm];
          const pR = this.phi[r * n + cp];
          const pU = this.phi[rm * n + c];
          const pD = this.phi[rp * n + c];

          const dphiR = (pD - pU) * (0.5 * invDx);
          const dphiC = (pR - pL) * (0.5 * invDx);
          const gNorm = Math.hypot(dphiR, dphiC);
          const nr = gNorm > 1e-8 ? dphiR / gNorm : 0;
          const nc = gNorm > 1e-8 ? dphiC / gNorm : 0;

          const cosTh = Math.max(-1, Math.min(1, nr * this.headUr[i] + nc * this.headUc[i]));
          const sin2Th = Math.max(0, 1 - cosTh * cosTh);
          const lw = this.lwRatio[i];
          const ecc = Math.sqrt(Math.max(0, 1 - 1 / (lw * lw)));
          const a = this.rosHead[i] / (1 + ecc);
          const cFocus = a * ecc;
          const b = a / lw;
          const speed = Math.max(0, cFocus * cosTh + Math.sqrt(a * a * cosTh * cosTh + b * b * sin2Th));

          const dxm = (pC - pL) * invDx;
          const dxp = (pR - pC) * invDx;
          const dym = (pC - pU) * invDx;
          const dyp = (pD - pC) * invDx;
          const gradUp = Math.sqrt(
            Math.max(dxm, 0) ** 2 + Math.min(dxp, 0) ** 2 + Math.max(dym, 0) ** 2 + Math.min(dyp, 0) ** 2
          );
          phiNext[i] = Math.max(-1e5, pC - subDt * speed * gradUp);
        }
      }
      this.phi = phiNext;
    }
  }

  _forecastWorldModel(dtMin, maxRos) {
    // Fast 8-step System-1 lookahead on a cloned phi array
    const n = this.n;
    const dx = this.dx;
    const invDx = 1.0 / dx;
    let phiFut = new Float32Array(this.phi);
    if (maxRos > 1e-4) {
      const lookMin = dtMin * 10.0;
      const nSub = Math.min(24, Math.max(1, Math.ceil((lookMin * maxRos) / (0.4 * dx))));
      const subDt = lookMin / nSub;
      for (let s = 0; s < nSub; s++) {
        const next = new Float32Array(phiFut);
        for (let r = 0; r < n; r++) {
          const rm = Math.max(0, r - 1);
          const rp = Math.min(n - 1, r + 1);
          for (let c = 0; c < n; c++) {
            const i = r * n + c;
            if (this.firebreak[i] || this.rosHead[i] <= 1e-4) continue;
            const cm = Math.max(0, c - 1);
            const cp = Math.min(n - 1, c + 1);
            const dxm = (phiFut[i] - phiFut[r * n + cm]) * invDx;
            const dxp = (phiFut[r * n + cp] - phiFut[i]) * invDx;
            const dym = (phiFut[i] - phiFut[rm * n + c]) * invDx;
            const dyp = (phiFut[rp * n + c] - phiFut[i]) * invDx;
            const g = Math.sqrt(
              Math.max(dxm, 0) ** 2 + Math.min(dxp, 0) ** 2 + Math.max(dym, 0) ** 2 + Math.min(dyp, 0) ** 2
            );
            next[i] = phiFut[i] - subDt * this.rosHead[i] * 0.65 * g;
          }
        }
        phiFut = next;
      }
    }

    const wm16 = new Array(256).fill(0);
    const f = n / 16;
    const wmFront = [];
    for (let br = 0; br < 16; br++) {
      for (let bc = 0; bc < 16; bc++) {
        let sum = 0;
        for (let dr = 0; dr < f; dr++) {
          for (let dc = 0; dc < f; dc++) {
            const idx = (br * f + dr) * n + (bc * f + dc);
            if (phiFut[idx] <= 0) sum += 1;
          }
        }
        wm16[br * 16 + bc] = Number((sum / (f * f)).toFixed(2));
      }
    }
    for (let r = 0; r < n && wmFront.length < 55; r++) {
      for (let c = 0; c < n && wmFront.length < 55; c++) {
        const idx = r * n + c;
        if (phiFut[idx] <= 0 && this.phi[idx] > 0 && !this.firebreak[idx]) {
          wmFront.push([r, c]);
        }
      }
    }
    return { wm16, wmFront };
  }

  step(dtMin = 2.0) {
    const dtSec = dtMin * 60.0;
    const { maxRos, maxByram, resMin, wur, wuc } = this._computeRothermelFields();
    this._stepLevelSet(dtMin, maxRos);

    const activePts = [];
    const burnoutMin = Math.max(4.5, resMin * 15.0);
    const fracBurn = Math.min(0.65, dtMin / burnoutMin);

    for (let i = 0; i < this.nn; i++) {
      if (this.phi[i] <= 0 && !this.burned[i] && !this.firebreak[i] && this.fuel[i] > 0.05) {
        this.burned[i] = 1;
        this.state[i] = 2;
        this.tempK[i] = Math.max(this.tempK[i], 920.0);
      } else if (
        this.phi[i] > 0 &&
        this.phi[i] < 0.75 * this.dx &&
        this.state[i] === 0 &&
        !this.firebreak[i] &&
        this.rosHead[i] > 1e-3
      ) {
        this.state[i] = 1;
        this.tempK[i] = Math.max(this.tempK[i], 430.0);
      }

      if (this.state[i] === 2) {
        this.fuel[i] = Math.max(0, this.fuel[i] - this.initFuel[i] * fracBurn);
        this.tempK[i] = Math.max(this.tempK[i], 860.0 + 160.0 * Math.min(1, this.fuel[i] / 2.5));
        if (this.fuel[i] <= 0.12) this.state[i] = 3;
        else activePts.push(i);
      } else if (this.state[i] === 3) {
        this.tempK[i] = 295.0 + 0.72 * (this.tempK[i] - 295.0);
        if (this.tempK[i] < 390.0) this.state[i] = 4;
      }
    }

    // Albini 3D spotting embers & smoke
    const windMs = Math.max(0, this.windMph) * MPH_TO_MS;
    if (this.enableSpotting && this.windMph > 45.0 && activePts.length > 0) {
      const nSpawn = Math.min(8, Math.max(1, Math.floor(activePts.length / 20)));
      for (let k = 0; k < nSpawn; k++) {
        const idx = activePts[Math.floor(Math.random() * activePts.length)];
        const ib = this.byram[idx];
        if (ib > 600 && Math.random() < 0.45) {
          const r = Math.floor(idx / this.n);
          const c = idx % this.n;
          const maxZ = Math.min(240, Math.max(30, 4.2 * Math.pow(ib, 0.36)));
          this.embers.push({
            r,
            c,
            z: this.elev[idx] + 15,
            vr: wur * windMs * 0.45 + (Math.random() - 0.5) * 2.0,
            vc: wuc * windMs * 0.45 + (Math.random() - 0.5) * 2.0,
            vz: 5.5 + Math.random() * 3.0,
            maxZ: this.elev[idx] + maxZ,
            vt: 2.6 + Math.random() * 1.2,
          });
        }
      }
    }

    const keptEmbers = [];
    const dtSub = dtSec / 8.0;
    for (const e of this.embers) {
      let landed = false;
      let oob = false;
      for (let s = 0; s < 8; s++) {
        e.r += (e.vr * dtSub) / this.dx;
        e.c += (e.vc * dtSub) / this.dx;
        if (e.z >= e.maxZ && e.vz > 0) e.vz = -e.vt;
        else if (e.vz > -e.vt) e.vz = Math.max(-e.vt, e.vz - 0.35 * dtSub);
        e.z = Math.min(e.maxZ, e.z + e.vz * dtSub);
        const ri = Math.round(e.r);
        const ci = Math.round(e.c);
        if (ri < 0 || ri >= this.n || ci < 0 || ci >= this.n) {
          oob = true;
          break;
        }
        const idx = ri * this.n + ci;
        if (e.z <= this.elev[idx] && e.vz < 0) {
          landed = true;
          if ((this.state[idx] === 0 || this.state[idx] === 1) && this.fuel[idx] > 0.2 && this.moisture < SH7.mx && !this.firebreak[idx]) {
            this.igniteAt(e.r, e.c, 0.65 * this.dx);
          }
          break;
        }
      }
      if (!landed && !oob) keptEmbers.push(e);
    }
    this.embers = keptEmbers.slice(-60);

    if (activePts.length > 0) {
      const nSm = Math.min(12, Math.max(1, Math.floor(activePts.length / 15)));
      for (let k = 0; k < nSm; k++) {
        const idx = activePts[Math.floor(Math.random() * activePts.length)];
        this.smoke.push({
          r: Math.floor(idx / this.n) + (Math.random() - 0.5),
          c: (idx % this.n) + (Math.random() - 0.5),
          z: this.elev[idx] + 45,
          age: 0,
        });
      }
    }
    const keptSmoke = [];
    for (const sp of this.smoke) {
      sp.r += wur * (0.35 + 0.018 * this.windMph) + (Math.random() - 0.5) * 0.4;
      sp.c += wuc * (0.35 + 0.018 * this.windMph) + (Math.random() - 0.5) * 0.4;
      sp.z += 22.0;
      sp.age += 1;
      if (sp.age < 14 && sp.r >= 0 && sp.r < this.n && sp.c >= 0 && sp.c < this.n) keptSmoke.push(sp);
    }
    this.smoke = keptSmoke.slice(-110);

    // Coarse 8x8 GOES thermal view & surprise St
    const goes = new Array(64).fill(0);
    const f = this.n / 8;
    let diffSum = 0;
    for (let br = 0; br < 8; br++) {
      for (let bc = 0; bc < 8; bc++) {
        let sum = 0;
        for (let dr = 0; dr < f; dr++) {
          for (let dc = 0; dc < f; dc++) {
            const idx = (br * f + dr) * this.n + (bc * f + dc);
            sum += Math.min(1, Math.max(0, (this.tempK[idx] - 310.0) / 700.0));
          }
        }
        const val = sum / (f * f);
        goes[br * 8 + bc] = Number(val.toFixed(2));
        diffSum += Math.abs(val - this.prevGoes[br * 8 + bc]);
        this.prevGoes[br * 8 + bc] = val;
      }
    }
    const innov = (diffSum / 64.0) * 22.0;
    const surpriseSt = Math.min(4.5, Math.max(0.15, 0.35 + innov));

    this.timeMin += dtMin;
    this.stepIdx += 1;

    let burnedCount = 0;
    let wuiLoss = 0;
    for (let i = 0; i < this.nn; i++) {
      if (this.burned[i]) {
        burnedCount++;
        wuiLoss += this.wuiVal[i] * 100.0;
      }
    }
    const cellAreaKm2 = (this.dx / 1000.0) ** 2;
    const wm = this._forecastWorldModel(dtMin, maxRos);

    return {
      state: Array.from(this.state, (x) => String(x)).join(""),
      bulldozers: [],
      embers: this.embers.map((e) => [Number(e.r.toFixed(2)), Number(e.c.toFixed(2)), Number(e.z.toFixed(1))]),
      smoke: this.smoke.map((sp) => [Number(sp.r.toFixed(2)), Number(sp.c.toFixed(2)), Number(sp.z.toFixed(1)), sp.age]),
      goes_8x8: goes,
      wm_16x16: wm.wm16,
      wm_front: wm.wmFront,
      metrics: {
        time_min: Number(this.timeMin.toFixed(1)),
        wind_mph: Number(this.windMph.toFixed(1)),
        wind_dr: wur,
        wind_dc: wuc,
        burned_area_km2: Number((burnedCount * cellAreaKm2).toFixed(2)),
        wui_protected_pct: Number((100.0 - wuiLoss).toFixed(2)),
        firebreak_progress_pct: 100.0,
        active_embers: this.embers.length,
        surprise_st: Number(surpriseSt.toFixed(2)),
        smoke_occlusion_pct: Number(Math.min(100, (this.smoke.length / 110.0) * 18.0).toFixed(1)),
        max_ros_m_min: Number(maxRos.toFixed(1)),
        max_byram_kw_m: Number(maxByram.toFixed(1)),
      },
      alert:
        this.moisture >= SH7.mx
          ? {
              title: `Physical Extinction (M_f=${(this.moisture * 100).toFixed(0)}% ≥ M_x=15%)`,
              msg: "Rothermel moisture damping η_M = 0.0; surface fire cannot propagate.",
            }
          : null,
    };
  }
}
