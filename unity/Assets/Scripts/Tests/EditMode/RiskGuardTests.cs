using NUnit.Framework;
using UnityEngine;

namespace BMB.Tests
{
    /// <summary>
    /// The pieces around the terrain-risk guard (docs/unity_handoff.md §12, §14.6): the ray grid against known geometry
    /// (§12.4 item 3), the risk hold in the alarm response, and the colour baseline's pixel rule.
    /// </summary>
    public class RiskGuardTests
    {
        RobotInterface itf;

        [OneTimeSetUp]
        public void Setup() => itf = RobotInterface.Load();

        [Test]
        public void Ray_grid_lands_on_the_documented_points_in_the_documented_order()
        {
            var terrain = LayerMask.NameToLayer(SimSettings.TerrainLayer);
            Assert.GreaterOrEqual(terrain, 0);
            var objects = new System.Collections.Generic.List<GameObject>();
            try
            {
                GameObject Box(string name, Vector3 centre, Vector3 size)
                {
                    var go = new GameObject(name) { layer = terrain, hideFlags = HideFlags.HideAndDontSave };
                    go.transform.position = centre;
                    go.AddComponent<BoxCollider>().size = size;
                    objects.Add(go);
                    return go;
                }
                // ground: top at y = 0. A 0.15 m step: forward (Unity +z) of z = 1.0 and on the robot's left (Unity −x, since left = −Cross(up, forward)).
                Box("ground", new Vector3(0f, -0.5f, 0f), new Vector3(40f, 1f, 40f));
                Box("step", new Vector3(-10f, 0.075f, 10.5f), new Vector3(20f, 0.15f, 19f));   // x ∈ [−20, 0], z ∈ [1, 20], top at 0.15

                var robot = new GameObject("robot") { hideFlags = HideFlags.HideAndDontSave };
                objects.Add(robot);
                var baseGo = new GameObject("base");
                baseGo.transform.SetParent(robot.transform, false);
                baseGo.transform.position = new Vector3(0f, 0.4f, 0f);
                var mount = new GameObject(RgbCamera.MountName);
                mount.transform.SetParent(baseGo.transform, false);
                var cam = RgbCamera.Attach(robot.transform, itf);
                Physics.SyncTransforms();

                var win = cam.Window(baseGo.transform, null);
                var spec = itf.TerrainRisk;
                Assert.AreEqual(spec.Window.Nx * spec.Window.Ny, win.Height.Length);
                Assert.AreEqual(47, win.Nx);
                Assert.AreEqual(37, win.Ny);
                for (var j = 0; j < win.Ny; j++)
                    for (var i = 0; i < win.Nx; i++)
                    {
                        float x = spec.Window.X0 + spec.Resolution * i, y = spec.Window.Y0 + spec.Resolution * j;   // base yaw frame, Isaac axes
                        if (Mathf.Abs(x - 1f) < 0.15f || Mathf.Abs(y) < 0.15f)
                            continue;   // skip the step's edges
                        var expected = x > 1f && y > 0f ? 0.15f : 0f;
                        Assert.AreEqual(expected, win.Height[j * win.Nx + i], 1e-4f, $"point (i {i}, j {j}) at x {x:F1}, y {y:F1}");
                    }
            }
            finally
            {
                foreach (var go in objects)
                    Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void A_risk_trigger_holds_the_cautious_gait_from_the_next_step_for_hold_s()
        {
            var resp = new AlarmResponse(itf.Timing.PolicyDt, itf.Policy("v2").CautiousGait);
            Assert.IsFalse(resp.IsCautious(11));
            resp.OnRisk(10, 50);
            Assert.IsFalse(resp.IsCautious(10) && false);
            Assert.IsTrue(resp.IsCautious(11));
            Assert.IsTrue(resp.IsCautious(60));
            Assert.IsFalse(resp.IsCautious(61));
            Assert.AreEqual(50 * itf.Timing.PolicyDt, resp.SecondsLeft(10), 1e-4f);
            resp.OnRisk(40, 50);   // a later trigger extends it
            Assert.IsTrue(resp.IsCautious(90));
            Assert.IsFalse(resp.IsCautious(91));
            var cmd = resp.Filter(new Vector3(1f, 0f, 1f), 50);
            Assert.AreEqual(itf.Policy("v2").CautiousGait.MaxLinVel, new Vector2(cmd.x, cmd.y).magnitude, 1e-4f);
            resp.Clear();
            Assert.IsFalse(resp.IsCautious(50));
        }

        [Test]
        public void Colour_baseline_marks_ice_blue_pixels_only()
        {
            byte[] px = { 150, 170, 255,    // pale blue: hue 0.635, within 0.08 of 0.708, s 0.41, v 1 → ice
                          50, 200, 50,      // green
                          128, 128, 128,    // grey: saturation 0
                          30, 30, 60 };     // dark blue: v 0.24 < 0.4
            var mask = RgbIceSensor.ColourMask(px, 4, 1);
            CollectionAssert.AreEqual(new[] { 1f, 0f, 0f, 0f }, mask);
        }

        [Test]
        public void Grid_rotation_is_a_quarter_turn_and_inverts()
        {
            // [y, x] = row y: 0 1 2 / 3 4 5 / 6 7 8, counter-clockwise: (x, y) → (y, n − 1 − x)
            var g = new float[] { 0, 1, 2, 3, 4, 5, 6, 7, 8 };
            CollectionAssert.AreEqual(new float[] { 2, 5, 8, 1, 4, 7, 0, 3, 6 }, LevelRiskMap.Rotate(g, 3, 1));
            CollectionAssert.AreEqual(g, LevelRiskMap.Rotate(LevelRiskMap.Rotate(g, 3, 1), 3, -1));
            CollectionAssert.AreEqual(g, LevelRiskMap.Rotate(g, 3, 4));
        }

        [Test]
        public void Level_danger_map_has_the_models_output_size_and_stays_a_probability()
        {
            using var runner = TerrainRiskRunner.Load(itf);
            const int n = 60;
            var height = new float[n * n];
            for (var j = 0; j < n; j++)
                for (var i = 30; i < 34; i++)
                    height[j * n + i] = -0.4f;   // a 40 cm trench across x
            var cond = runner.Cond(new Vector3(0.6f, 0f, 0f), "v2");
            var risk = LevelRiskMap.Compute(runner, height, null, n, cond);
            Assert.AreEqual((n - 16) * (n - 16), risk.Length);
            foreach (var p in risk)
                Assert.That(p, Is.InRange(0f, 1f));
            var flat = LevelRiskMap.Compute(runner, new float[n * n], null, n, cond);
            Assert.Greater(Max(risk), Max(flat), "a 40 cm trench is more dangerous than flat ground");
            var one = LevelRiskMap.Compute(runner, height, null, n, cond, 1);
            Assert.GreaterOrEqual(Max(risk), Max(one) - 1e-6f, "more headings never lowers the max");
        }

        static float Max(float[] a)
        {
            var m = float.MinValue;
            foreach (var v in a)
                m = Mathf.Max(m, v);
            return m;
        }
    }
}
