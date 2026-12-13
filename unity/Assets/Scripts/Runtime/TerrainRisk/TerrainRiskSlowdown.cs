using System;
using UnityEngine;

namespace BMB
{
    /// <summary>
    /// The proactive slowdown rule of docs/unity_handoff.md §12.2 (yaml terrain_risk.slowdown), as pure functions: the
    /// command corridor over the output cells, the risk ahead, and the decision. Port of
    /// models/terrain_risk/evaluate.py::corridor_mask and export/test_risk_parity.py.
    /// </summary>
    public static class TerrainRiskSlowdown
    {
        /// <summary>|(vx, vy)| at or below this: the corridor is the disc of <see cref="StillRadius"/> around the base.</summary>
        public const float MinSpeed = 0.1f;
        public const float StillRadius = 0.4f;

        /// <summary>
        /// Output cells (row-major [outNy, outNx], x fastest) within corridor.half_width of the segment from the base
        /// along the command direction, corridor.length long.
        /// </summary>
        public static bool[] CorridorMask(TerrainRiskSpec spec, float vx, float vy)
        {
            int nx = spec.OutNx, ny = spec.OutNy;
            var mask = new bool[nx * ny];
            var speed = Mathf.Sqrt(vx * vx + vy * vy);
            var moving = speed > MinSpeed;
            float dx = 1f, dy = 0f;
            if (moving)
            {
                dx = vx / Mathf.Max(speed, 1e-6f);
                dy = vy / Mathf.Max(speed, 1e-6f);
            }
            var c = spec.Slowdown.Corridor;
            for (var j = 0; j < ny; j++)
                for (var i = 0; i < nx; i++)
                {
                    var (cx, cy) = spec.CellCentre(i, j);
                    if (moving)
                    {
                        var along = cx * dx + cy * dy;
                        var across = Mathf.Abs(-cx * dy + cy * dx);
                        mask[j * nx + i] = along >= 0f && along <= c.Length && across <= c.HalfWidth;
                    }
                    else
                        mask[j * nx + i] = cx * cx + cy * cy <= StillRadius * StillRadius;
                }
            return mask;
        }

        /// <summary>
        /// Max over the corridor of risk channel 0 (minus <paramref name="riskNoIce"/> channel 0 if given), floored at 0.
        /// Both arrays are the runner's [2, outNy, outNx] output.
        /// </summary>
        public static float RiskAhead(TerrainRiskSpec spec, float[] risk, float[] riskNoIce, bool[] mask)
        {
            var n = spec.OutNx * spec.OutNy;
            if (risk.Length != 2 * n || mask.Length != n || (riskNoIce != null && riskNoIce.Length != risk.Length))
                throw new ArgumentException("risk, risk_no_ice and the corridor mask must have the model's output shape");
            var best = 0f;
            for (var k = 0; k < n; k++)
                if (mask[k])
                    best = Mathf.Max(best, riskNoIce == null ? risk[k] : risk[k] - riskNoIce[k]);
            return best;
        }

        /// <summary>Trigger kind of a policy ("total" or "ice_excess"): ice_excess needs a second run with ice all 0.</summary>
        public static bool NeedsNoIceRun(TerrainRiskSpec spec, string policy) => spec.Slowdown.Trigger[policy] == "ice_excess";

        /// <summary>The policy's trigger value from the two runs (<paramref name="riskNoIce"/> only for ice_excess).</summary>
        public static float TriggerValue(TerrainRiskSpec spec, string policy, float[] risk, float[] riskNoIce, bool[] mask) =>
            RiskAhead(spec, risk, NeedsNoIceRun(spec, policy) ? riskNoIce : null, mask);

        public static bool SlowDown(TerrainRiskSpec spec, string policy, float triggerValue) => triggerValue > spec.Slowdown.Threshold[policy];
    }
}
