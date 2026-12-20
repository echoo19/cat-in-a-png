/**
 * Fixed architectural specification for the active physical print-and-scan model.
 * Contains ZERO trained weights, ZERO biases, and ZERO reference image data.
 * Locked to Astra's final v4 192×192 architecture (36,864 active weights, interior stem row swap).
 */
export const ACTIVE_PHYSICAL_SPEC = {
  family: "physical_v4",
  arch: "v4",
  version: "v4-192-final",
  sha256: "66761926dcd1f226151bb75139a30ec8ad4731ce1ee7c2e30785a0b247d32c0f",
  side: 192,
  tile: 3,
  inputSize: 64,
  widths: [16, 16, 20, 20, 24, 36, 48],
  poolAfter: [0, 2, 4],
  stemRowSwap: true, // swaps pixel rows 0..2 with rows (side/4)..(side/4+2) before 3x3 tile extraction
  alphaFirst: 0.99,
  alphaRest: 0.985,
  centerMode: "group4_36",
  activation: "gelu",
  logitScale: 8.0,
  classes: ["cat", "not_cat"],
  metrics: {
    clean: "85.33% (2,688 / 3,150 held-out test)",
    simEasyClean: "84.96% mean across 30/30 locked simulated easy bursts (clean queries)",
    simOrdinaryClean: "83.85% mean across 27/30 locked simulated ordinary bursts (clean queries)",
    simOrdinaryJoint: "79.36% mean across 27/30 locked simulated ordinary bursts (degraded queries)",
    simStressClean: "63.85% mean across 25/30 locked simulated stress bursts (clean queries)",
    physical: "Pending real print & iPhone capture (unverified)",
  },
};
