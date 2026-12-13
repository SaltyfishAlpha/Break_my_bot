using System;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using NUnit.Framework;

namespace BMB.Tests
{
    /// <summary>
    /// docs/unity_handoff.md §12.4: the terrain-risk ONNX against the Isaac reference windows
    /// (experiments/w3_reference/go2_terrain_risk.json, written by export/export_risk_onnx.py), the corridor masks, the
    /// risk ahead and the slowdown decision.
    /// </summary>
    public class TerrainRiskTests
    {
        const float OnnxTol = 1e-5f;

        RobotInterface itf;
        TerrainRiskSpec spec;
        JObject doc;

        [OneTimeSetUp]
        public void Setup()
        {
            itf = RobotInterface.Load();
            spec = itf.TerrainRisk;
            var path = RepoPaths.ReferenceJson("terrain_risk");
            if (!File.Exists(path))
                Assert.Ignore($"missing {path} (written on the Linux machine; git pull)");
            doc = JObject.Parse(File.ReadAllText(path));
        }

        static float[] Flat(JToken t) => t.SelectMany(r => r is JArray ? r.Select(v => (float)v) : new[] { (float)r }).ToArray();
        static float[] Flat2(JToken t) => t.SelectMany(a => a.SelectMany(r => r.Select(v => (float)v))).ToArray();

        [Test]
        public void Spec_matches_the_reference_layout()
        {
            Assert.NotNull(spec, "robot_interface.yaml has no terrain_risk");
            var lay = doc["layout"];
            Assert.AreEqual((int)lay["nx"], spec.Window.Nx);
            Assert.AreEqual((int)lay["ny"], spec.Window.Ny);
            Assert.AreEqual((float)lay["x0"], spec.Window.X0, 1e-6);
            Assert.AreEqual((float)lay["y0"], spec.Window.Y0, 1e-6);
            Assert.AreEqual((float)lay["res"], spec.Resolution, 1e-6);
            Assert.AreEqual(31, spec.OutNx);
            Assert.AreEqual(21, spec.OutNy);
            var (x, y) = spec.CellCentre(0, 0);
            Assert.AreEqual(-0.5f, x, 1e-5);
            Assert.AreEqual(-1.0f, y, 1e-5);
        }

        [Test]
        public void Corridor_risk_ahead_and_decision_match_Isaac()
        {
            foreach (var w in doc["windows"])
            {
                var cond = Flat(w["cond"]);
                var mask = TerrainRiskSlowdown.CorridorMask(spec, cond[0], cond[1]);
                var expected = Flat(w["corridor_mask"]).Select(v => v > 0.5f).ToArray();
                CollectionAssert.AreEqual(expected, mask, "corridor mask");

                var risk = Flat2(w["risk"]);
                var noIce = Flat2(w["risk_no_ice"]);
                Assert.AreEqual((float)w["risk_ahead"], TerrainRiskSlowdown.RiskAhead(spec, risk, null, mask), 1e-6);
                Assert.AreEqual((float)w["risk_ahead_ice_excess"], TerrainRiskSlowdown.RiskAhead(spec, risk, noIce, mask), 1e-6);

                var policy = (string)w["policy"];
                Assert.AreEqual((string)w["trigger"], spec.Slowdown.Trigger[policy]);
                Assert.AreEqual((float)w["threshold"], spec.Slowdown.Threshold[policy], 1e-9);
                var value = TerrainRiskSlowdown.TriggerValue(spec, policy, risk, noIce, mask);
                Assert.AreEqual((bool)w["slow_down"], TerrainRiskSlowdown.SlowDown(spec, policy, value), $"slow_down (value {value})");
            }
        }

        [Test]
        public void Still_command_uses_the_disc_around_the_base()
        {
            var mask = TerrainRiskSlowdown.CorridorMask(spec, 0.05f, 0f);
            Assert.IsTrue(mask.Any());
            for (var j = 0; j < spec.OutNy; j++)
                for (var i = 0; i < spec.OutNx; i++)
                {
                    var (x, y) = spec.CellCentre(i, j);
                    Assert.AreEqual(x * x + y * y <= 0.16f, mask[j * spec.OutNx + i]);
                }
        }

        [Test]
        public void Onnx_matches_Isaac_with_and_without_ice()
        {
            using var runner = TerrainRiskRunner.Load(itf);
            int h = spec.Window.Ny, w = spec.Window.Nx;
            foreach (var win in doc["windows"])
            {
                var height = Flat(win["height"]);
                var ice = Flat(win["ice"]);
                var cond = runner.Cond(new UnityEngine.Vector3(Flat(win["cond"])[0], Flat(win["cond"])[1], Flat(win["cond"])[2]), (string)win["policy"]);
                CollectionAssert.AreEqual(Flat(win["cond"]), cond, "cond vector");
                AssertClose(Flat2(win["risk"]), runner.Run(height, ice, h, w, cond), "risk");
                AssertClose(Flat2(win["risk_no_ice"]), runner.Run(height, null, h, w, cond), "risk_no_ice");
            }
        }

        [Test]
        public void Whole_level_grid_runs_with_dynamic_size()
        {
            using var runner = TerrainRiskRunner.Load(itf);
            const int h = 60, w = 80;
            var risk = runner.Run(new float[h * w], null, h, w, runner.Cond(new UnityEngine.Vector3(0.6f, 0f, 0f), "v2"));
            Assert.AreEqual(2 * (h - 16) * (w - 16), risk.Length);
            Assert.IsTrue(risk.All(p => p >= 0f && p <= 1f));
        }

        static void AssertClose(float[] expected, float[] actual, string what)
        {
            Assert.AreEqual(expected.Length, actual.Length, what);
            var worst = 0f;
            for (var k = 0; k < expected.Length; k++)
                worst = Math.Max(worst, Math.Abs(expected[k] - actual[k]));
            Assert.LessOrEqual(worst, OnnxTol, $"{what}: max |Δ| {worst:E2}");
        }
    }
}
