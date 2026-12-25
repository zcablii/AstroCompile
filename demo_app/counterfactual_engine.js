/* AstroCompile — Client-Side Calibrated Bekker-Wong / Janosi-Hanamoto Counterfactual Solver
 * Pure ES module port of demo_app/server.py:compute_bekker_janosi_counterfactual (1:1 parity < 1e-6).
 * Runs natively in static deployments (GitHub Pages, Hugging Face Spaces, local http.server)
 * with zero backend dependency and zero network latency.
 */

function roundTo(val, digits) {
  const factor = Math.pow(10, digits);
  return Math.round((val + Number.EPSILON) * factor) / factor;
}

function numOr(val, fallback) {
  return val === undefined || val === null ? fallback : Number(val);
}

/**
 * Calibrated Bekker-Wong sinkage + Janosi-Hanamoto traction-slip perturbation solver.
 * Anchors baseline (g=g0, lambda_K=1.0, d_phi=0, d_slope=0) to the compiled PyChrono SCM
 * traverse profile (`scm_trace` or `waypoints`), then applies physically grounded Bekker-Wong
 * sinkage scaling and Mohr-Coulomb / Janosi-Hanamoto traction-demand perturbations.
 *
 * @param {object} payload
 * @returns {object}
 */
export function computeBekkerJanosiCounterfactual(payload = {}) {
  const baseGravity = Math.max(0.5, numOr(payload.base_gravity_mps2, 3.72076));
  const gravity = Math.max(0.5, Math.min(15.0, numOr(payload.gravity_mps2, baseGravity)));
  const stiffnessScale = Math.max(0.25, Math.min(3.0, numOr(payload.stiffness_scale, 1.0)));
  const frictionDeltaDeg = Math.max(-12.0, Math.min(12.0, numOr(payload.friction_delta_deg, 0.0)));
  const slopeOffsetDeg = Math.max(-10.0, Math.min(25.0, numOr(payload.slope_offset_deg, 0.0)));

  const baseKPhi = Math.max(1.5e5, numOr(payload.base_k_phi, 2.4e6));
  const baseCohesion = Math.max(0.0, numOr(payload.base_cohesion_pa, 2000.0));
  const baseFriction = Math.max(18.0, Math.min(46.0, numOr(payload.base_friction_deg, 35.0)));
  const baseN = Math.max(0.6, Math.min(1.5, numOr(payload.base_n_sinkage, 1.05)));
  const baseJanosiK = Math.max(0.005, numOr(payload.base_janosi_k_m, 0.022));

  const points =
    (Array.isArray(payload.scm_trace) && payload.scm_trace.length > 0 && payload.scm_trace) ||
    (Array.isArray(payload.waypoints) && payload.waypoints.length > 0 && payload.waypoints) ||
    [];

  const isMoonBase = baseGravity < 2.5;
  const roverMassKg = isMoonBase ? 450.0 : 1025.0;
  const nWheels = isMoonBase ? 4 : 6;
  const wheelB = isMoonBase ? 0.20 : 0.42;
  const contactL = isMoonBase ? 0.24 : 0.34;
  const areaW = wheelB * contactL;
  const normalBase0 = (roverMassKg * baseGravity) / nWheels;

  const gammaC0 = Math.min(
    0.32,
    Math.max(0.06, (areaW * Math.min(baseCohesion, 4500.0)) / Math.max(normalBase0, 50.0))
  );
  const phi0Deg = Math.min(38.0, baseFriction);
  const phiNewDeg = Math.max(14.0, Math.min(46.0, phi0Deg + frictionDeltaDeg));
  const tanPhi0 = Math.tan((phi0Deg * Math.PI) / 180.0);
  const tanPhiNew = Math.tan((phiNewDeg * Math.PI) / 180.0);

  const kPhiEff = baseKPhi * stiffnessScale;
  const cohesionEff = baseCohesion * stiffnessScale;
  const janosiKEff = Math.max(0.005, baseJanosiK / Math.sqrt(stiffnessScale));

  const curve = [];
  const slips = [];
  const sinksCm = [];

  for (let idx = 0; idx < points.length; idx++) {
    const pt = points[idx] || {};
    const pitch0 = numOr(pt.pitch, 0.0);
    const pitchEff = Math.max(-30.0, Math.min(42.0, pitch0 + slopeOffsetDeg));
    const a0 = (Math.max(-30.0, Math.min(38.0, pitch0)) * Math.PI) / 180.0;
    const a1 = (pitchEff * Math.PI) / 180.0;

    let z0Cm;
    if (pt.sink_cm !== undefined && pt.sink_cm !== null && Number(pt.sink_cm) > 0.05) {
      z0Cm = Math.max(0.45, Number(pt.sink_cm));
    } else {
      const pStatic = (normalBase0 * Math.cos(a0)) / areaW;
      z0Cm = Math.max(
        0.7,
        Math.min(8.0, Math.pow(pStatic / Math.min(baseKPhi, 3.5e6), 1.0 / baseN) * 100.0)
      );
    }

    const gRatio = gravity / baseGravity;
    const cosRatio = Math.max(0.35, Math.cos(a1)) / Math.max(0.35, Math.cos(a0));
    const zNewCm = Math.min(
      24.0,
      Math.max(0.25, z0Cm * Math.pow((gRatio * cosRatio) / stiffnessScale, 1.0 / baseN))
    );

    const rComp0 = 0.075 * Math.pow(z0Cm / 1.5, 0.85);
    const rGrade0 = Math.max(0.0, Math.sin(a0)) + 0.18 * Math.max(0.0, -Math.sin(a0));
    const cap0 = Math.max(0.18, gammaC0 + Math.cos(a0) * tanPhi0);
    const R0 = (rComp0 + rGrade0) / cap0;

    const rComp1 =
      0.075 * Math.pow(zNewCm / 1.5, 0.85) * Math.pow(1.0 / stiffnessScale, 0.25);
    const rGrade1 = Math.max(0.0, Math.sin(a1)) + 0.18 * Math.max(0.0, -Math.sin(a1));
    const cap1 = Math.max(
      0.14,
      gammaC0 * Math.pow(stiffnessScale, 0.55) * Math.pow(baseGravity / gravity, 0.45) +
        Math.cos(a1) * tanPhiNew
    );
    const R1 = (rComp1 + rGrade1) / cap1;

    let s0;
    if (pt.slip !== undefined && pt.slip !== null) {
      s0 = Math.min(0.92, Math.max(0.015, Number(pt.slip)));
    } else {
      s0 = Math.min(0.90, Math.max(0.02, 1.0 - Math.exp(-Math.max(0.04, 0.48 * R0))));
    }

    const u0 = -Math.log(Math.max(0.04, 1.0 - s0));
    const ratioR = Math.max(0.25, Math.min(6.0, R1 / Math.max(R0, 0.05)));
    const yieldSurge =
      Math.max(0.0, 1.65 * (R1 - 0.62)) - Math.max(0.0, 1.65 * (R0 - 0.62));
    const uNew = Math.max(
      0.01,
      u0 * Math.pow(ratioR, 1.45) * Math.pow(stiffnessScale, -0.35) + yieldSurge
    );
    const slip = Math.min(0.96, Math.max(0.01, 1.0 - Math.exp(-uNew)));

    slips.push(slip);
    sinksCm.push(zNewCm);
    curve.push({
      dist: roundTo(numOr(pt.dist, idx * 2.0), 2),
      slip: roundTo(slip, 4),
      sink_cm: roundTo(zNewCm, 2),
      pitch_eff: roundTo(pitchEff, 2),
    });
  }

  const meanSlip = slips.length ? slips.reduce((a, b) => a + b, 0) / slips.length : 0.0;
  const maxSlip = slips.length ? Math.max(...slips) : 0.0;
  const meanSink = sinksCm.length ? sinksCm.reduce((a, b) => a + b, 0) / sinksCm.length : 0.0;

  let risk;
  if (maxSlip >= 0.45 || meanSlip >= 0.25) {
    risk = "HIGH RISK";
  } else if (maxSlip >= 0.25 || meanSlip >= 0.15) {
    risk = "CAUTION";
  } else {
    risk = "SAFE";
  }

  return {
    ok: true,
    params_effective: {
      gravity_mps2: roundTo(gravity, 3),
      k_phi: roundTo(kPhiEff, 1),
      cohesion_pa: roundTo(cohesionEff, 1),
      friction_deg: roundTo(phiNewDeg, 2),
      janosi_k_m: roundTo(janosiKEff, 4),
    },
    mean_slip: roundTo(meanSlip, 4),
    max_slip: roundTo(maxSlip, 4),
    mean_sinkage_cm: roundTo(meanSink, 2),
    risk_status: risk,
    curve,
  };
}
