using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace BMB.Editor
{
    /// <summary>
    /// <c>BMB/Eval/RGB ice</c> (docs/unity_handoff.md §14.7, rule 3 of experiments/w9_rgb_ice/README.md): the closed loop of the
    /// terrain-risk slowdown with four sources for its visible-ice input, on ice levels (half the ice hidden, held-out
    /// appearance families hex / planks), v1 and v2 walking one command per episode for 1000 policy steps.
    ///
    /// Arms: <c>none</c> (ice input off: the slowdown sees geometry only), <c>privileged</c> (the level's own ice map),
    /// <c>rgb</c> (camera → TinySeg → memory) and <c>colour</c> (camera → HSV box → memory). Pairing as §13.2: robot e of seed s
    /// has the same level, tile, spawn, payload, gains and command in every arm (draws seeded by (seed, e)); a level holds
    /// <see cref="Options.RobotsPerLevel"/> robots, one per tile, even e = v1 and odd e = v2. A fall resets the robot to its
    /// spawn, like Isaac's eval, so falls per 100 m are comparable.
    ///
    /// The scene is an ordinary saved one (<see cref="RgbDataGenerator.ScenePath"/>), as for the data generator: rendering has
    /// never been checked in a preview scene. Output: <c>experiments/w9_rgb_ice/closed_loop/unity/runs/&lt;run_id&gt;/{per_env.csv, args.json}</c>,
    /// the columns of <see cref="ClosedLoopEval.Columns"/>; <c>mode</c> = arm, <c>terrain</c> = unity_ice. Summary on Linux:
    /// <c>python isaac/closed_loop_summary.py experiments/w9_rgb_ice/closed_loop/unity</c>.
    /// </summary>
    public static class RgbIceEval
    {
        public static readonly string[] Arms = { "none", "privileged", "rgb", "colour" };
        public static string OutputDir => Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "experiments", "w9_rgb_ice", "closed_loop", "unity"));

        const float IceMu = 0.1f, PFree = 0.2f, MeanPatches = 6f, SideMin = 0.4f, SideMax = 2.5f, SpawnClear = 1.2f;
        const int IceWindowSteps = 50;   // a fall is an ice fall if a foot was on ice within the last second (Isaac: ICE_WINDOW)

        public sealed class Options
        {
            public int RobotsPerLevel = 36;
            public int Levels = 6;
            public int Steps = 1000;
            public int[] Seeds = { 0, 1, 2 };
            public string[] Arms = RgbIceEval.Arms;
            public string[] Families = AppearanceRandomizer.Round2HeldOutFamilies;
            public int TilesPerSide = 6;
            public float Border = 20f;
            public float HiddenFraction = 0.5f;
            public string OutDir = OutputDir;
            public bool Resume = true;
        }

        public static string RunId(string arm, int seed) => $"unity_ice_{arm}_s{seed}";

        sealed class Robot
        {
            public Go2Controller C;
            public RgbCamera Cam;
            public TerrainRiskGuard Guard;
            public RgbIceSensor Sensor;
            public GameObject Go, ControllerGo;
            public int Env, Policy;
            public ClosedLoopEval.EnvCommand Command;
            public Vector3 LastPos;
            public double Dist;
            public int Steps, CautiousSteps, Falls, FirstFall = -1;
            public int LastVisible = -1_000_000, LastHidden = -1_000_000;
            public readonly int[] FallKind = new int[3];   // none, visible, hidden
        }

        static int Seed(int a, int b, int c) => unchecked(a * 1000003 + b * 7919 + c * 104729 + 29);

        sealed class Level : IDisposable
        {
            public GameObject Go;
            public Material Ground;
            public FrictionZones Zones;
            public AppearanceRandomizer Randomizer;
            public List<GroundFeature> Tiles;
            public Color Sky;
            public string Family;

            public void Dispose()
            {
                Randomizer?.Dispose();
                if (Go != null)
                    UnityEngine.Object.DestroyImmediate(Go);
                if (Ground != null)
                    UnityEngine.Object.DestroyImmediate(Ground);
            }
        }

        static float Lerp(System.Random r, float a, float b) => a + (float)r.NextDouble() * (b - a);

        static int Poisson(System.Random rng, float mean)
        {
            var l = Math.Exp(-mean);
            var k = 0;
            var p = 1.0;
            do { k++; p *= rng.NextDouble(); } while (p > l);
            return k - 1;
        }

        static Level BuildLevel(Options o, RobotInterface itf, Light sun, int seed, int levelIndex)
        {
            var size = o.TilesPerSide * IsaacTiles.Size + 2f * o.Border;
            var lv = new Level { Ground = new Material(W3Scenes.LevelMaterial()) { hideFlags = HideFlags.DontSave } };
            lv.Go = new GameObject("RgbIceEvalLevel") { hideFlags = HideFlags.DontSave };
            lv.Go.SetActive(false);
            lv.Go.layer = LayerMask.NameToLayer(SimSettings.TerrainLayer);
            var level = lv.Go.AddComponent<LevelGround>();
            level.Configure(new Vector2(size, size), lv.Ground, W3Scenes.GroundFriction(itf));
            lv.Zones = lv.Go.AddComponent<FrictionZones>();
            lv.Zones.Configure(new Vector2(size, size));
            lv.Go.SetActive(true);
            lv.Tiles = UnityEval.TileLayout(o.TilesPerSide, Seed(seed, levelIndex, 1), IsaacTiles.V2Mix, new Vector2(0f, 1f));
            foreach (var f in lv.Tiles)
                level.Add(f, refresh: false);
            level.Refresh();

            var rng = new System.Random(Seed(seed, levelIndex, 2));
            var areas = new List<Rect>();
            foreach (var f in lv.Tiles)
            {
                var rect = new Rect(f.centre.x - IsaacTiles.Size / 2f, f.centre.y - IsaacTiles.Size / 2f, IsaacTiles.Size, IsaacTiles.Size);
                areas.Add(rect);
                if (rng.NextDouble() < PFree)
                    continue;
                var n = Poisson(rng, MeanPatches);
                var centre = new Vector3(f.centre.x, 0f, f.centre.y);
                for (var k = 0; k < n; k++)
                {
                    var c = new Vector3(rect.xMin + (float)rng.NextDouble() * rect.width, 0f, rect.yMin + (float)rng.NextDouble() * rect.height);
                    var sides = new Vector2(Lerp(rng, SideMin, SideMax), Lerp(rng, SideMin, SideMax));
                    var yaw = (float)rng.NextDouble() * Mathf.PI;
                    var hidden = rng.NextDouble() < o.HiddenFraction;
                    lv.Zones.PaintRect(c, sides, yaw, IceMu, hidden, rect, centre, SpawnClear);
                }
            }
            Physics.SyncTransforms();
            lv.Family = o.Families[levelIndex % o.Families.Length];
            lv.Randomizer = new AppearanceRandomizer(sun, lv.Ground, lv.Zones, null);
            lv.Randomizer.Apply2(Seed(seed, levelIndex, 3), lv.Family, AppearanceRandomizer.LightMode.Round2, areas);
            lv.Zones.RebuildOverlay();
            Physics.SyncTransforms();
            var skyRng = new System.Random(Seed(seed, levelIndex, 4));
            lv.Sky = Color.HSVToRGB(Lerp(skyRng, 0.52f, 0.62f), Lerp(skyRng, 0.1f, 0.5f), Lerp(skyRng, 0.6f, 1f));
            return lv;
        }

        /// <summary>Runs one arm of one seed over all levels and writes its run directory; yields progress 0–1.</summary>
        public static IEnumerator<float> RunArm(string arm, int seed, Options o)
        {
            var runId = RunId(arm, seed);
            var itf = RobotInterface.Load();
            var prevMode = Physics.simulationMode;
            Physics.simulationMode = SimulationMode.Script;
            var sun = UnityEngine.Object.FindFirstObjectByType<Light>();
            var policies = new[] { PolicyRunner.Load("rough", itf), PolicyRunner.Load("v2", itf) };
            var risk = TerrainRiskRunner.Load(itf);
            RgbIceRunner rgbRunner = arm == "rgb" ? RgbIceRunner.Load(itf) : null;
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(Go2Setup.PrefabPath);
            var rows = new List<(Robot r, string policy)>();
            var decimation = itf.Timing.Decimation;
            var half = (o.TilesPerSide * IsaacTiles.Size + 2f * o.Border) / 2f - 1f;
            var triggers = 0;
            var updates = 0;
            try
            {
                for (var L = 0; L < o.Levels; L++)
                {
                    using var lv = BuildLevel(o, itf, sun, seed, L);
                    var order = UnityEval.TileOrder(lv.Tiles.Count, Seed(seed, L, 5));
                    var robots = new List<Robot>();
                    var perLevel = Math.Min(o.RobotsPerLevel, lv.Tiles.Count);
                    for (var k = 0; k < perLevel; k++)
                    {
                        var e = L * o.RobotsPerLevel + k;
                        var p = e % 2;
                        var draw = UnityEval.EnvDraw.Sample(seed, e, itf.NumJoints);
                        var tile = lv.Tiles[order[k % order.Length]];
                        var r = new Robot { Env = e, Policy = p, Command = ClosedLoopEval.EnvCommand.Sample(draw) };
                        r.Go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
                        r.Go.name = $"Go2_{e}";
                        var pos = new Vector3(tile.centre.x, 0f, tile.centre.y) + draw.Offset;
                        r.Go.transform.SetPositionAndRotation(new Vector3(pos.x, itf.InitBaseHeight + 0.1f, pos.z), Quaternion.Euler(0f, draw.Yaw, 0f));
                        var body = r.Go.GetComponent<Go2Body>();
                        body.ApplyRuntimeSettings();
                        r.ControllerGo = new GameObject($"Go2Controller_{e}") { hideFlags = HideFlags.DontSave };
                        r.C = r.ControllerGo.AddComponent<Go2Controller>();
                        r.C.Configure(body, p == 0 ? "rough" : "v2", resetAfterFall: true, footFrictionMu: 1f, sharedPolicy: policies[p]);
                        r.C.ExternallyStepped = true;
                        r.C.Zones = lv.Zones;
                        Physics.SyncTransforms();
                        r.C.Initialize();
                        r.C.SetFallCriteria(0f, 0f);   // base contact only, as Isaac's eval
                        draw.ApplyDynamics(r.C);
                        r.Cam = RgbCamera.Attach(r.Go.transform, itf);
                        r.Cam.Cam.backgroundColor = lv.Sky;
                        r.Guard = new TerrainRiskGuard(r.C, r.Cam, lv.Zones,
                            arm == "privileged" ? RiskIceSource.Privileged : arm == "none" ? RiskIceSource.Off : RiskIceSource.Rgb, risk);
                        if (arm == "rgb" || arm == "colour")
                        {
                            r.Sensor = new RgbIceSensor(r.Cam, itf, arm == "rgb" ? RgbIceMode.Model : RgbIceMode.Colour, rgbRunner);
                            r.Guard.Sensor = r.Sensor;
                        }
                        r.LastPos = body.BasePosition;
                        var rr = r;
                        r.C.Fell += (c, reason) =>
                        {
                            rr.Falls++;
                            if (rr.FirstFall < 0)
                                rr.FirstFall = rr.Steps;
                            var recentVis = rr.Steps - rr.LastVisible <= IceWindowSteps;
                            var recentHid = rr.Steps - rr.LastHidden <= IceWindowSteps;
                            // Isaac: the ice code seen most recently within the last second (visible wins ties)
                            var kind = !(recentVis || recentHid) ? 0 : (rr.LastVisible >= rr.LastHidden ? 1 : 2);
                            rr.FallKind[kind]++;
                            rr.LastVisible = rr.LastHidden = -1_000_000;
                        };
                        robots.Add(r);
                    }
                    Physics.SyncTransforms();

                    for (var step = 0; step < o.Steps; step++)
                    {
                        foreach (var r in robots)
                        {
                            r.C.CommandOverride = r.Command.At(CommandSampler.Heading(r.C.Body.BaseRotation));
                            if (r.C.Response.IsCautious(r.C.EpisodeStep))
                                r.CautiousSteps++;
                        }
                        for (var i = 0; i < decimation; i++)
                        {
                            foreach (var r in robots)
                                r.C.ControlStep();
                            Physics.defaultPhysicsScene.Simulate(itf.Timing.PhysicsDt);
                        }
                        foreach (var r in robots)
                        {
                            var body = r.C.Body;
                            var p = body.BasePosition;
                            var d = new Vector2(p.x - r.LastPos.x, p.z - r.LastPos.z).magnitude;
                            r.LastPos = p;
                            if (d < 1f)   // a reset teleports back to the spawn
                                r.Dist += d;
                            r.Steps++;
                            for (var f = 0; f < 4; f++)
                            {
                                var kind = lv.Zones.KindAt(body.FootPosition(f));
                                if (kind == FrictionZones.KindVisibleIce)
                                    r.LastVisible = r.Steps;
                                else if (kind == FrictionZones.KindHiddenIce)
                                    r.LastHidden = r.Steps;
                            }
                            if (Mathf.Abs(p.x) > half || Mathf.Abs(p.z) > half)
                                r.C.ResetRobot();   // left the arena: not a fall
                        }
                        yield return (L + (step + 1f) / o.Steps) / o.Levels;
                    }

                    foreach (var r in robots)
                    {
                        triggers += r.Guard.Triggers;
                        updates += r.Guard.Updates;
                        rows.Add((r, r.Policy == 0 ? "v1" : "v2"));
                        r.Guard.Dispose();
                        r.Sensor?.Dispose();
                        r.C.Shutdown();
                        UnityEngine.Object.DestroyImmediate(r.ControllerGo);
                        UnityEngine.Object.DestroyImmediate(r.Go);
                    }
                }
                Write(runId, arm, seed, o, rows, triggers, updates);
            }
            finally
            {
                foreach (var p in policies)
                    p.Dispose();
                risk.Dispose();
                rgbRunner?.Dispose();
                Physics.simulationMode = prevMode;
            }
        }

        static string I(int v) => v.ToString(CultureInfo.InvariantCulture);
        static string F(double v) => v.ToString("0.####", CultureInfo.InvariantCulture);

        static void Write(string runId, string arm, int seed, Options o, List<(Robot r, string policy)> rows, int triggers, int updates)
        {
            var dir = Path.Combine(o.OutDir, "runs", runId);
            Directory.CreateDirectory(dir);
            var csv = new StringBuilder(string.Join(",", ClosedLoopEval.Columns)).Append('\n');
            foreach (var (r, policy) in rows.OrderBy(x => x.r.Policy).ThenBy(x => x.r.Env))
            {
                // event "none": whole-run terrain; falls_total counts every fall (a fall resets the robot, as Isaac's eval)
                csv.Append(string.Join(",", runId, "unity", "unity_ice", I(seed), arm, "", "", "", policy, I(r.Env), "none",
                    "1", r.Falls > 0 ? "1" : "0", I(r.FirstFall), I(r.Steps), F(r.Dist), I(r.CautiousSteps),
                    "-1", "0", I(r.Falls), F(r.Dist), I(r.CautiousSteps), "0",
                    I(r.FallKind[0]), I(r.FallKind[1]), I(r.FallKind[2]))).Append('\n');
            }
            File.WriteAllText(Path.Combine(dir, "per_env.csv"), csv.ToString());
            File.WriteAllText(Path.Combine(dir, "args.json"),
                $"{{\"steps\": {o.Steps}, \"levels\": {o.Levels}, \"robots_per_level\": {o.RobotsPerLevel}, \"arm\": \"{arm}\", \"seed\": {seed}, " +
                $"\"engine\": \"unity\", \"terrain\": \"unity_ice\", \"families\": [{string.Join(", ", o.Families.Select(f => "\"" + f + "\""))}], " +
                $"\"hidden_fraction\": {F(o.HiddenFraction)}, \"risk_updates\": {updates}, \"risk_triggers\": {triggers}, " +
                $"\"solver\": \"{UnityEval.SolverName}\"}}\n");
        }

        // --- job driver -------------------------------------------------------------------------------------------------

        static IEnumerator<float> job;
        static int progressId = -1;
        static Stopwatch jobClock;
        static readonly Stopwatch budget = new Stopwatch();

        public static IEnumerator<float> RunAll(Options o)
        {
            var total = (float)(o.Seeds.Length * o.Arms.Length);
            var done = 0;
            var clock = Stopwatch.StartNew();
            foreach (var seed in o.Seeds)
                foreach (var arm in o.Arms)
                {
                    if (o.Resume && File.Exists(Path.Combine(o.OutDir, "runs", RunId(arm, seed), "per_env.csv")))
                    {
                        done++;
                        Debug.Log($"[BMB] RGB ice eval: {RunId(arm, seed)} exists, skipped ({done}/{total})");
                        continue;
                    }
                    var armClock = Stopwatch.StartNew();
                    using (var it = RunArm(arm, seed, o))
                        while (it.MoveNext())
                        {
                            Report((done + it.Current) / total, $"{arm} seed {seed} ({done + 1}/{(int)total})");
                            yield return (done + it.Current) / total;
                        }
                    done++;
                    Debug.Log($"[BMB] RGB ice eval: {RunId(arm, seed)} done in {armClock.Elapsed.TotalMinutes:F1} min ({done}/{total}, {clock.Elapsed.TotalMinutes:F0} min so far)");
                }
            Debug.Log($"[BMB] RGB ice eval done in {clock.Elapsed.TotalMinutes:F1} min: {o.OutDir}");
        }

        static void Report(float progress, string what)
        {
            if (progressId >= 0 && Progress.Exists(progressId))
                Progress.Report(progressId, progress, what);
        }

        public static void Start(Options o, string title)
        {
            if (job != null)
            {
                Debug.LogWarning("[BMB] an RGB ice evaluation is already running");
                return;
            }
            if (EditorApplication.isPlaying)
            {
                Debug.LogError("[BMB] RGB ice eval: leave Play mode first");
                return;
            }
            if (EditorSceneManager.GetActiveScene().path != RgbDataGenerator.ScenePath)
            {
                if (!File.Exists(RgbDataGenerator.ScenePath))
                    RgbDataGenerator.BuildScene();
                else
                    EditorSceneManager.OpenScene(RgbDataGenerator.ScenePath, OpenSceneMode.Single);
            }
            job = RunAll(o);
            jobClock = Stopwatch.StartNew();
            progressId = Progress.Start("BMB RGB ice eval", title);
            Progress.RegisterCancelCallback(progressId, () => { Stop("cancelled"); return true; });
            EditorApplication.update += Tick;
            AssemblyReloadEvents.beforeAssemblyReload += OnReload;
            Debug.Log($"[BMB] RGB ice eval started ({UnityEval.SolverName}): {title}");
        }

        static void Tick()
        {
            if (job == null)
                return;
            budget.Restart();
            try
            {
                while (budget.ElapsedMilliseconds < 300)
                    if (!job.MoveNext())
                    {
                        Stop(null);
                        return;
                    }
            }
            catch (Exception ex)
            {
                Debug.LogException(ex);
                Stop("failed");
            }
        }

        static void OnReload() => Stop("interrupted by a script reload");

        static void Stop(string reason)
        {
            EditorApplication.update -= Tick;
            AssemblyReloadEvents.beforeAssemblyReload -= OnReload;
            job?.Dispose();
            job = null;
            if (progressId >= 0 && Progress.Exists(progressId))
                Progress.Finish(progressId, reason == null ? Progress.Status.Succeeded : reason == "cancelled" ? Progress.Status.Canceled : Progress.Status.Failed);
            progressId = -1;
            if (reason != null)
                Debug.LogWarning($"[BMB] RGB ice eval {reason} after {jobClock?.Elapsed.TotalMinutes:F1} min");
        }

        [MenuItem("BMB/Eval/RGB ice")]
        static void FullMenu() => Start(new Options(), "none / privileged / rgb / colour × seeds 0-2, 216 robots per seed");

        [MenuItem("BMB/Eval/RGB ice: quick check")]
        static void QuickMenu() => Start(new Options
        {
            Levels = 1, RobotsPerLevel = 6, Steps = 100, Seeds = new[] { 0 }, Resume = false,
            OutDir = Path.Combine(Path.GetTempPath(), "bmb_rgb_ice_quick"),
        }, "quick check: 6 robots, 100 steps, seed 0, all arms (output in the temp folder)");

        [MenuItem("BMB/Eval/RGB ice: time one arm")]
        static void TimeMenu() => Start(new Options
        {
            Arms = new[] { "rgb" }, Seeds = new[] { 0 }, Levels = 1, Resume = false,
            OutDir = Path.Combine(OutputDir, "timing"),
        }, "time one arm: rgb, seed 0, one level of 36 robots");

        [MenuItem("BMB/Eval/RGB ice: cancel")]
        static void CancelMenu() => Stop("cancelled");

        [MenuItem("BMB/Eval/RGB ice: cancel", true)]
        static bool CancelValidate() => job != null;
    }
}
