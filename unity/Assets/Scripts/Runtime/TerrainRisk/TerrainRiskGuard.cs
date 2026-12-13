using System;
using UnityEngine;

namespace BMB
{
    /// <summary>Where the terrain-risk model's visible-ice input comes from (docs/unity_handoff.md §12.5, §14.6).</summary>
    public enum RiskIceSource
    {
        /// <summary>All zeros: height-only behaviour.</summary>
        Off,
        /// <summary>The level's own ice map: 1 where the ray hits visible ice.</summary>
        Privileged,
        /// <summary>The robot's camera: <see cref="RgbIceSensor"/> memory.</summary>
        Rgb,
    }

    /// <summary>
    /// The proactive slowdown of docs/unity_handoff.md §12.2 on one robot: every terrain_risk.slowdown.update_period_s it casts
    /// the 47 × 37 window, builds the ice channel from <see cref="Source"/>, runs the terrain-risk model (twice for
    /// ice_excess), takes the max risk over the corridor of the player's own command and, above the policy's threshold, makes
    /// the controller's <see cref="AlarmResponse"/> cautious for hold_s. It never touches the command itself.
    /// </summary>
    public sealed class TerrainRiskGuard : IDisposable
    {
        readonly Go2Controller controller;
        readonly TerrainRiskRunner runner;
        readonly TerrainRiskSpec spec;
        readonly RgbCamera camera;
        readonly FrictionZones zones;
        readonly string policy;
        readonly int periodSteps, holdSteps;
        readonly bool ownsRunner;
        float[] ice, iceOff;
        double[] pts;

        public bool Enabled { get; set; } = true;
        public RiskIceSource Source { get; set; }
        /// <summary>Required for <see cref="RiskIceSource.Rgb"/>.</summary>
        public RgbIceSensor Sensor { get; set; }
        public int Updates { get; private set; }
        public int Triggers { get; private set; }
        /// <summary>Trigger value of the last update (max over the corridor of the policy's risk; floored at 0).</summary>
        public float LastValue { get; private set; }
        public float Threshold => spec.Slowdown.Threshold[policy];
        /// <summary>Risk channel 0 of the last update [outNy · outNx] (the forward heat map), and the corridor mask.</summary>
        public float[] LastRisk { get; private set; }
        public bool[] LastCorridor { get; private set; }
        public int MapNx => spec.OutNx;
        public int MapNy => spec.OutNy;
        public string Policy => policy;

        public TerrainRiskGuard(Go2Controller controller, RgbCamera camera, FrictionZones zones, RiskIceSource source,
                                TerrainRiskRunner sharedRunner = null)
        {
            this.controller = controller;
            this.camera = camera;
            this.zones = zones;
            Source = source;
            var itf = controller.Interface;
            spec = itf.TerrainRisk ?? throw new InvalidOperationException("robot_interface.yaml has no terrain_risk");
            policy = WorldModelSpec.PolicyName(controller.Variant) ?? throw new InvalidOperationException($"no terrain-risk policy for {controller.Variant}");
            periodSteps = Mathf.Max(1, Mathf.RoundToInt(spec.Slowdown.UpdatePeriodS / itf.Timing.PolicyDt));
            holdSteps = Mathf.Max(1, Mathf.RoundToInt(spec.Slowdown.HoldS / itf.Timing.PolicyDt));
            runner = sharedRunner;
            if (runner == null)
            {
                runner = TerrainRiskRunner.Load(itf);
                ownsRunner = true;
            }
            controller.PolicyStepped += OnPolicyStep;
            controller.WasReset += OnReset;
        }

        void OnReset(Go2Controller _)
        {
            Sensor?.Reset();
            LastValue = 0f;
        }

        void OnPolicyStep(Go2Controller c)
        {
            if (!Enabled || c.EpisodeStep % periodSteps != 0)
                return;
            Evaluate(c.EpisodeStep);
        }

        /// <summary>One slowdown update at episode step <paramref name="step"/> (public for tests).</summary>
        public void Evaluate(int step)
        {
            var itf = controller.Interface;
            var win = camera.Window(controller.Body.Root.transform, zones);
            int nx = win.Nx, ny = win.Ny, n = nx * ny;
            if (ice == null || ice.Length != n)
            {
                ice = new float[n];
                iceOff = new float[n];
            }

            var root = controller.Body.Root.transform;
            var posI = IsaacFrame.PolarToIsaac(root.position);
            var fwdI = IsaacFrame.PolarToIsaac(root.forward);
            var yaw = Math.Atan2(fwdI.y, fwdI.x);
            pts = RgbIceProjection.WindowPoints(posI.x, posI.y, yaw, win.Height, nx, ny, spec.Window.X0, spec.Window.Y0, spec.Resolution);

            switch (Source)
            {
                case RiskIceSource.Privileged:
                    for (var k = 0; k < n; k++)
                        ice[k] = win.Ice[k] == FrictionZones.KindVisibleIce ? 1f : 0f;
                    break;
                case RiskIceSource.Rgb:
                    if (Sensor == null)
                        throw new InvalidOperationException("RiskIceSource.Rgb needs a Sensor");
                    var q = IsaacFrame.QuatToIsaac(root.rotation);   // (w, x, y, z) in (x, y, z, w)
                    Sensor.Update(win, pts, new double[] { posI.x, posI.y, posI.z }, RgbIceProjection.QuatToMatrix(q.x, q.y, q.z, q.w),
                                  step * (double)itf.Timing.PolicyDt, ice);
                    break;
                default:
                    Array.Clear(ice, 0, n);
                    break;
            }

            var cmd = controller.RawCommand;   // the player's command, never the slowed one
            var cond = runner.Cond(cmd, policy);
            var risk = runner.Run(win.Height, ice, ny, nx, cond);
            float[] riskNoIce = null;
            if (TerrainRiskSlowdown.NeedsNoIceRun(spec, policy))
                riskNoIce = runner.Run(win.Height, null, ny, nx, cond);
            var mask = TerrainRiskSlowdown.CorridorMask(spec, cmd.x, cmd.y);
            var value = TerrainRiskSlowdown.TriggerValue(spec, policy, risk, riskNoIce, mask);

            Updates++;
            LastValue = value;
            LastRisk = LastRisk != null && LastRisk.Length == spec.OutNx * spec.OutNy ? LastRisk : new float[spec.OutNx * spec.OutNy];
            Array.Copy(risk, 0, LastRisk, 0, LastRisk.Length);
            LastCorridor = mask;
            if (TerrainRiskSlowdown.SlowDown(spec, policy, value))
            {
                Triggers++;
                controller.Response.OnRisk(step, holdSteps);
            }
        }

        public void Dispose()
        {
            controller.PolicyStepped -= OnPolicyStep;
            controller.WasReset -= OnReset;
            if (ownsRunner)
                runner?.Dispose();
        }
    }
}
