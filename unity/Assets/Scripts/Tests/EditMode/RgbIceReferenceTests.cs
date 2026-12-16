using System;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using NUnit.Framework;

namespace BMB.Tests
{
    /// <summary>
    /// docs/unity_handoff.md §14.7: the RGB visible-ice pipeline against experiments/w3_reference/go2_rgb_ice.json
    /// (export/export_rgb_onnx.py): ONNX probs, the window projection (observed, p_observed, range), and the memory and ice
    /// channel over the consecutive reference frames. The reference threshold is its own fixed one, not the yaml's.
    /// </summary>
    public class RgbIceReferenceTests
    {
        const float OnnxTol = 1e-5f;
        const double ProjTol = 1e-5;

        RobotInterface itf;
        RgbIceSpec spec;
        JObject doc;

        [OneTimeSetUp]
        public void Setup()
        {
            itf = RobotInterface.Load();
            spec = itf.RgbIce;
            var path = RepoPaths.ReferenceJson("rgb_ice");
            if (!File.Exists(path))
                Assert.Ignore($"missing {path} (written on the Linux machine; git pull)");
            doc = JObject.Parse(File.ReadAllText(path));
        }

        static float[] F(JToken t) => t["data"].Select(v => (float)v).ToArray();
        static double[] D(JToken t) => t["data"].Select(v => (double)v).ToArray();
        static int[] Shape(JToken t) => t["shape"].Select(v => (int)v).ToArray();

        static double[] Rot(JToken pose)
        {
            var q = pose["quat_wxyz"].Select(v => (double)v).ToArray();
            return RgbIceProjection.QuatToMatrix(q[0], q[1], q[2], q[3]);
        }

        static double[] Pos(JToken pose) => pose["pos"].Select(v => (double)v).ToArray();

        [Test]
        public void Yaml_spec_has_the_memory_and_threshold_the_reference_uses()
        {
            Assert.NotNull(spec.Memory);
            Assert.AreEqual(0.1, spec.Memory.Res, 1e-12);
            Assert.AreEqual(2.0, spec.Memory.MaxAgeS, 1e-12);
            Assert.Greater(spec.Threshold, 0.0);
            Assert.AreEqual(3, doc["frames"].Count());
        }

        [Test]
        public void Onnx_probs_match_the_reference()
        {
            using var runner = RgbIceRunner.Load(itf);
            foreach (var fr in doc["frames"])
            {
                var rgb = F(fr["rgb_hwc_uint8"]).Select(v => (byte)v).ToArray();
                var probs = runner.Run(rgb);
                var want = F(fr["probs"]);
                CollectionAssert.AreEqual(new[] { 3, runner.OutHeight, runner.OutWidth }, Shape(fr["probs"]));
                Assert.AreEqual(want.Length, probs.Length);
                var worst = 0f;
                for (var k = 0; k < want.Length; k++)
                    worst = Math.Max(worst, Math.Abs(want[k] - probs[k]));
                Assert.LessOrEqual(worst, OnnxTol, $"probs max |Δ| {worst:E2}");
            }
        }

        [Test]
        public void Window_points_match_the_reference()
        {
            var lay = itf.TerrainRisk.Window;
            foreach (var fr in doc["frames"])
            {
                var b = Pos(fr["base"]);
                var pts = RgbIceProjection.WindowPoints(b[0], b[1], (double)fr["base_yaw"], F(fr["window_height"]), lay.Nx, lay.Ny, lay.X0, lay.Y0, itf.TerrainRisk.Resolution);
                var want = D(fr["window_points"]);
                Assert.AreEqual(want.Length, pts.Length);
                for (var k = 0; k < want.Length; k++)
                    Assert.AreEqual(want[k], pts[k], 1e-5, $"point component {k}");
            }
        }

        [Test]
        public void Observation_and_memory_match_the_reference_over_consecutive_frames()
        {
            var proj = new RgbIceProjection(spec.Camera);
            var mem = new IceMemoryMap(spec.Memory);
            var threshold = (double)doc["threshold"];
            foreach (var fr in doc["frames"])
            {
                var pts = D(fr["window_points"]);
                var n = pts.Length / 3;
                var probs = F(fr["probs"]);
                var h = Shape(fr["probs"])[1];
                var w = Shape(fr["probs"])[2];
                var probIce = probs.Skip(h * w).Take(h * w).ToArray();   // class 1 = visible ice
                var occluded = F(fr["window_occluded"]).Select(v => v > 0.5f).ToArray();
                var bp = Pos(fr["base"]);
                proj.CameraPose(bp, Rot(fr["base"]), out var camPos, out var camR);

                var p = new double[n];
                var range = new double[n];
                var seen = new bool[n];
                proj.Observe(camPos, camR, pts, probIce, h, w, occluded, p, range, seen);

                var wantSeen = F(fr["observed"]).Select(v => v > 0.5f).ToArray();
                var wantP = D(fr["p_observed"]);
                var wantRange = D(fr["range"]);
                for (var k = 0; k < n; k++)
                {
                    Assert.AreEqual(wantSeen[k], seen[k], $"observed[{k}]");
                    Assert.AreEqual(wantRange[k], range[k], ProjTol, $"range[{k}]");
                    if (seen[k])
                        Assert.AreEqual(wantP[k], p[k], ProjTol, $"p_observed[{k}]");
                    else
                        Assert.AreEqual(-1.0, wantP[k], "unobserved points are -1 in the reference");
                }

                mem.Update(pts, p, range, seen, (double)fr["t_s"]);
                var wantMem = D(fr["memory_p"]);
                var wantIce = F(fr["ice_channel"]);
                for (var k = 0; k < n; k++)
                {
                    var m = mem.Read(pts[3 * k], pts[3 * k + 1]);
                    if (wantMem[k] < 0)
                        Assert.IsTrue(double.IsNaN(m), $"memory_p[{k}] never observed");
                    else
                        Assert.AreEqual(wantMem[k], m, ProjTol, $"memory_p[{k}]");
                    Assert.AreEqual(wantIce[k], mem.IceChannel(pts[3 * k], pts[3 * k + 1], threshold), $"ice_channel[{k}]");
                }
            }
        }

        [Test]
        public void Memory_keeps_the_closest_observation_until_it_is_stale()
        {
            var mem = new IceMemoryMap(0.1, 2.0);
            double[] pt = { 1.0, 2.0, 0.0 };
            void Obs(double p, double range, double t) => mem.Update(pt, new[] { p }, new[] { range }, new[] { true }, t);
            Obs(0.9, 1.0, 0.0);
            Obs(0.1, 2.0, 0.5);                       // farther, fresh: kept
            Assert.AreEqual(0.9, mem.Read(1.0, 2.0), 1e-12);
            Obs(0.3, 1.0, 0.6);                       // equal range replaces
            Assert.AreEqual(0.3, mem.Read(1.0, 2.0), 1e-12);
            Obs(0.7, 2.0, 3.0);                       // farther but older than max_age_s: replaces
            Assert.AreEqual(0.7, mem.Read(1.0, 2.0), 1e-12);
            Assert.IsTrue(double.IsNaN(mem.Read(5.0, 5.0)));
            Assert.AreEqual(1f, mem.IceChannel(1.0, 2.0, 0.6));
            Assert.AreEqual(0f, mem.IceChannel(5.0, 5.0, 0.6));
            mem.Reset();
            Assert.AreEqual(0, mem.Count);
        }
    }
}
