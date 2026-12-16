using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Text;
using UnityEditor;
using UnityEngine;

namespace BMB.Editor
{
    /// <summary>
    /// The demo reel: scripted segments in Play mode (Playground scene), one PNG per frame on a fixed 30 fps game clock
    /// (<see cref="Time.captureFramerate"/>), plus each segment's captions in captions.json. Frames go to logs/demo/full/&lt;segment&gt;/;
    /// docs/media/make_demo.ps1 burns the captions in and joins the segments. Start one segment at a time (MCP execute_code:
    /// <c>BMB.Editor.DemoReel.Start("ice")</c>), then poll <see cref="Status"/>. Nothing here changes the scene for good:
    /// every segment starts from a clean level and the robot at its spawn.
    /// </summary>
    public static class DemoReel
    {
        public const int Fps = 30;

        /// <summary>The chase camera a little further back than the game's default, so the hazards around the robot show.</summary>
        const float DefaultZoom = 1.2f;

        public static string Root => Path.Combine(RepoPaths.RepoRoot, "logs", "demo", "full");

        public static readonly string[] Order =
        {
            "intro", "disturb", "ice", "fall", "build", "hidden_pit", "risk", "camera_ice", "pilot_map", "pilot_camera",
        };

        sealed class Caption
        {
            public float from, to;
            public string kicker, text;
        }

        sealed class Segment
        {
            public string Name;
            public float MaxSeconds;
            public float MinSeconds;
            public Action<Ctx> Setup;
            public Action<Ctx, int> Tick;
            public Func<Ctx, bool> Done;
            public readonly SortedDictionary<int, List<Action<Ctx>>> Cues = new SortedDictionary<int, List<Action<Ctx>>>();
            public readonly List<Caption> Captions = new List<Caption>();

            public Segment At(float seconds, Action<Ctx> a)
            {
                var f = Mathf.RoundToInt(seconds * Fps);
                if (!Cues.TryGetValue(f, out var list))
                    Cues[f] = list = new List<Action<Ctx>>();
                list.Add(a);
                return this;
            }

            public Segment Say(float from, float to, string kicker, string text)
            {
                Captions.Add(new Caption { from = from, to = to, kicker = kicker, text = text });
                return this;
            }
        }

        /// <summary>Everything a segment touches, found in the running Playground scene.</summary>
        sealed class Ctx
        {
            public Go2Controller C;
            public DisturbanceManager M;
            public GhostView Ghost;
            public ClaudePilot Pilot;
            public FollowCamera Cam;
            public GameUI Ui;
            public int FallsAtStart, SlowFrom = -1, FellAt = -1;
            public readonly List<string> Notes = new List<string>();

            public static Ctx Find(out string error)
            {
                var c = new Ctx
                {
                    M = UnityEngine.Object.FindFirstObjectByType<DisturbanceManager>(),
                    Ghost = UnityEngine.Object.FindFirstObjectByType<GhostView>(),
                    Pilot = UnityEngine.Object.FindFirstObjectByType<ClaudePilot>(),
                    Cam = UnityEngine.Object.FindFirstObjectByType<FollowCamera>(),
                    Ui = UnityEngine.Object.FindFirstObjectByType<GameUI>(),
                };
                c.C = c.M != null ? c.M.Controller : null;
                error = c.M == null ? "no DisturbanceManager: open the Playground scene" :
                        c.C == null || !c.C.Initialized ? "the robot is not running" : null;
                return c;
            }

            public Vector3 Pos => C.Body.BasePosition;

            public Vector3 Fwd
            {
                get
                {
                    var f = Vector3.ProjectOnPlane(C.Body.BaseRotation * Vector3.forward, Vector3.up);
                    return f.sqrMagnitude > 1e-6f ? f.normalized : Vector3.forward;
                }
            }

            public Vector3 Left => -Vector3.Cross(Vector3.up, Fwd);
            public float Yaw => Mathf.Atan2(Fwd.x, Fwd.z) * Mathf.Rad2Deg;

            /// <summary>A ground point <paramref name="ahead"/> m in front of the robot and <paramref name="left"/> m to its left.</summary>
            public Vector3 Ground(float ahead, float left = 0f)
            {
                var p = Pos + Fwd * ahead + Left * left;
                p.y = 0f;
                return p;
            }

            /// <summary>Velocity command in the robot's frame (x forward, y left, yaw rate).</summary>
            public void Walk(float vx, float yawRate = 0f, float vy = 0f) => C.CommandOverride = new Vector3(vx, vy, yawRate);

            /// <summary>A push of <paramref name="speed"/> m/s to the robot's left (negative: to its right).</summary>
            public void PushSide(float speed)
            {
                var v = IsaacFrame.PolarToIsaac(Left * speed);
                M.Push(new Vector2(v.x, v.y));
            }

            public void Ball(float side, float mass, float speed)
            {
                var origin = Pos + Left * side + Vector3.up * 0.3f;
                var target = Pos + C.Body.BaseComLinearVelocity * 0.6f;
                M.ThrowBall(origin, DisturbanceManager.AimVelocity(origin, target, speed), mass);
            }

            public void Tug(float leftNewtons, float seconds)
            {
                M.Record("drag", $"pulled the body for {seconds:0.0} s, {Mathf.Abs(leftNewtons):0} N", false);
                M.StartCoroutine(TugRoutine(Left * leftNewtons, seconds));
            }

            IEnumerator TugRoutine(Vector3 force, float seconds)
            {
                for (var t = 0f; t < seconds; t += Time.fixedDeltaTime)
                {
                    M.ApplyDragForce(C.Body.Root, C.Body.BasePosition, force, out _);
                    yield return new WaitForFixedUpdate();
                }
            }

            public GroundFeature Place(GroundFeatureType type, float ahead, float left, float width, float length, float height,
                                       int steps = 3, float slopeDeg = 15f, float yawOffset = 0f) =>
                M.PlaceObstacle(new GroundFeature
                {
                    type = type, size = new Vector2(width, length), height = height, steps = steps, slopeDeg = slopeDeg,
                    yawDeg = Yaw + yawOffset, seed = 7, difficulty = 0.5f,
                }, Ground(ahead, left));

            public void Ice(float ahead, float left, float radius, float mu = 0.05f, bool hidden = false) =>
                M.PaintFriction(Ground(ahead, left), radius, mu, true, hidden);

            public RiskAssist Risk => RiskAssist.For(C);

            /// <summary>Camera zoom (1 = the default chase view) and orbit, through the camera's private fields.</summary>
            public void View(float zoom, float pitchDeg = 0f, float yawDeg = 0f)
            {
                if (Cam == null)
                    return;
                var t = typeof(FollowCamera);
                const BindingFlags F = BindingFlags.Instance | BindingFlags.NonPublic;
                t.GetField("zoom", F)?.SetValue(Cam, zoom);
                t.GetField("orbitPitch", F)?.SetValue(Cam, pitchDeg);
                t.GetField("orbitYaw", F)?.SetValue(Cam, yawDeg);
            }

            /// <summary>No pilot, no hazards, training ranges, assists off, the ghost on, the robot back at its spawn.</summary>
            public void Clean()
            {
                var agent = Pilot != null ? Pilot.GetComponent<ClaudeApiAgent>() : null;
                if (agent != null && agent.Running)
                    agent.StopRun("demo reel");
                if (Pilot != null && Pilot.Challenge != null && Pilot.Challenge.Running)
                    Pilot.Challenge.Cancel("demo reel");
                if (Pilot != null && Pilot.Engaged)
                    Pilot.Release();
                if (Pilot != null)
                {
                    // the pilot keeps its last order across rounds, and robot_observe reports it: forget it, so a new round
                    // starts at order #1 with no order from the previous segment
                    typeof(ClaudePilot).GetField("<Order>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic)?.SetValue(Pilot, null);
                    typeof(ClaudePilot).GetField("nextOrderId", BindingFlags.Instance | BindingFlags.NonPublic)?.SetValue(Pilot, 1);
                }
                Time.timeScale = 1f;
                M.Select(null);
                M.HardMode = false;
                M.ClearBalls();
                M.ClearObstacles();
                M.ClearFriction();
                C.Body.SetPayload(0f, Vector3.zero);
                var risk = C.GetComponent<RiskAssist>();
                if (risk != null)
                {
                    if (risk.DangerMapShown)
                        risk.ToggleDangerMap();
                    risk.SetMode(RiskAssistMode.Off);
                }
                C.Response.Mode = AlarmResponseMode.Off;
                C.Response.Clear();
                if (Ghost != null)
                {
                    Ghost.Show = true;
                    Ghost.HorizonSeconds = 0.5f;
                }
                C.CommandOverride = Vector3.zero;
                C.ResetRobot();
                typeof(Go2Controller).GetField("<Falls>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic)?.SetValue(C, 0);
                M.Log.Clear();
                if (Ui != null)
                    Ui.ShowHelp(false);
                View(DefaultZoom);
            }

            /// <summary>Starts a Claude API run on VisionLevels level <paramref name="level"/> (live, not turn-based).</summary>
            public void StartPilot(int level, int seed, ClaudeApiAgent.VisionMode vision, int preset, float timeLimit)
            {
                var layout = VisionLevels.Make(level, seed);
                var pose = PilotPose.Of(C);
                M.HardMode = layout.HardMode;
                layout.Apply(M, C.Body.BasePosition, C.Body.BaseRotation * Vector3.forward);
                var goal = layout.GoalWorld(pose.Position, pose.Yaw);
                var agent = ClaudeApiAgent.For(Pilot);
                agent.SetPreset(preset);
                agent.Vision = vision;
                // demo rounds stay out of experiments/claude_pilot/results.jsonl (restored in Finish)
                if (!challengeWroteResults.HasValue)
                    challengeWroteResults = Pilot.Challenge.WriteResults;
                Pilot.Challenge.WriteResults = false;
                Pilot.Challenge.Begin(goal, null, timeLimit, turnBased: false);
                if (!agent.StartRun($"A round is running. Get the robot to the goal at ({goal.x:0.0}, {goal.y:0.0}) before time runs out. Start with robot_observe."))
                    Notes.Add("agent did not start: " + agent.LastError);
                Notes.Add($"level {level} seed {seed}: {layout.Describe()}");
            }
        }

        // --- the segments -------------------------------------------------------------------------------------------

        static Segment Build(string name)
        {
            switch (name)
            {
                case "intro":
                    return new Segment { Name = name, MaxSeconds = 14f, Setup = c => c.Clean() }
                        .At(1.0f, c => c.Walk(0.5f))
                        .At(5.0f, c => c.Walk(0.6f, 0.35f))
                        .At(9.0f, c => c.Walk(0.6f, -0.35f))
                        .At(12.0f, c => c.Walk(0.6f))
                        .Say(0.3f, 7f, "THE ROBOT", "A simulated Unitree Go2. Its walking policy, trained with PPO in Isaac Lab, runs here in Unity physics through ONNX.")
                        .Say(7f, 14f, "THE WORLD MODEL", "Beside the policy, a learned world model predicts every next step: surprise (σ), alarm evidence, fall risk, and the blue ghost 0.5 s ahead.");

                case "disturb":
                    return new Segment { Name = name, MaxSeconds = 37f, Setup = c => c.Clean() }
                        .At(0.3f, c => c.Walk(0.6f))
                        .At(2.5f, c => c.PushSide(0.9f))
                        .At(6.0f, c => c.PushSide(-1.0f))
                        .At(10.0f, c => c.Ball(-3.5f, 1.0f, 8f))
                        .At(13.0f, c => c.Ball(3.5f, 1.0f, 8f))
                        .At(15.0f, c => c.Walk(0.6f, 0.3f))
                        .At(18.0f, c => c.Walk(0.6f))
                        .At(19.0f, c => c.M.SetPayload(3f, new Vector3(0.05f, 0f, 0f)))
                        .At(26.0f, c => c.M.SetPayload(0f, Vector3.zero))
                        .At(28.0f, c => c.Tug(60f, 2.5f))
                        .Say(0.3f, 9.5f, "PUSH · TOOL 1", "A shove from the side. The model did not expect it: the surprise spikes and the alarm fires in the same step.")
                        .Say(9.5f, 18f, "BALL · TOOL 3", "Balls thrown at the robot. Each hit is a short surprise; the policy keeps its feet.")
                        .Say(18f, 27f, "PAYLOAD · TOOL 4", "A 3 kg payload lands on its back. The gait sags a little, and the world model sees it.")
                        .Say(27f, 37f, "DRAG · TOOL 2", "A tug on the body, as if pulled with the mouse.");

                case "ice":
                    return new Segment { Name = name, MaxSeconds = 23f, Setup = c => c.Clean() }
                        .At(0.3f, c => c.Walk(0.6f))
                        .At(0.5f, c => c.Ice(3.0f, 0f, 1.4f))
                        .At(11.0f, c => c.C.Response.Mode = AlarmResponseMode.Hold)
                        .At(11.2f, c => c.Ice(3.2f, 0f, 1.4f))
                        .Say(0.3f, 11f, "ICE · TOOL 5", "Ice ahead: friction drops to μ 0.05. The surprise builds up step by step until CUSUM raises the alarm. The ghost slips too.")
                        .Say(11f, 23f, "AUTO-CAUTION", "A player switch: after an alarm, walk at ≤ 0.3 m/s for 2 s. As a reflex it did not beat random alarms in our tests, so it is off by default.");

                case "fall":
                    return new Segment
                        {
                            Name = name, MaxSeconds = 20f, MinSeconds = 6f,
                            Setup = c =>
                            {
                                c.Clean();
                                c.M.HardMode = true;
                                c.Place(GroundFeatureType.Pit, 3.4f, 0f, 2.4f, 1.6f, 0.4f);
                                c.FallsAtStart = c.C.Falls;
                            },
                            // slow motion (0.3x) from the moment the predicted P(fall within 1 s) passes 25 %, for 2.5 s of video
                            Tick = (c, f) =>
                            {
                                var m = c.C.WorldModel;
                                if (c.SlowFrom < 0 && m != null && m.HasPrediction && m.Prediction.FallProb[2] > 0.25f)
                                {
                                    c.SlowFrom = f;
                                    Time.timeScale = 0.3f;
                                }
                                if (c.SlowFrom >= 0 && f == c.SlowFrom + 75)
                                    Time.timeScale = 1f;
                                if (c.FellAt < 0 && c.C.Falls > c.FallsAtStart)
                                {
                                    c.FellAt = f;
                                    c.Walk(0f);
                                }
                            },
                            Done = c => c.FellAt >= 0 && c.SlowFrom >= 0 && frame > Math.Max(c.FellAt, c.SlowFrom + 75) + 75,
                        }
                        .At(0.3f, c => c.Walk(0.6f))
                        .Say(0.3f, 20f, "FORESIGHT · HARD MODE", "A 40 cm pit, deeper than anything in training. As the robot drops in, its predicted chance of falling within 1 s jumps to about 45 % (slow motion). This time the policy catches itself.");

                case "build":
                    return new Segment
                        {
                            Name = name, MaxSeconds = 26f,
                            Setup = c =>
                            {
                                c.Clean();
                                c.View(1.25f, 12f);
                            },
                        }
                        .At(0.6f, c => c.Place(GroundFeatureType.Stairs, 3.2f, 0f, 2.0f, 0f, 0.1f, steps: 3))
                        .At(1.4f, c => c.Place(GroundFeatureType.Box, 4.4f, 1.9f, 2.4f, 0.5f, 0.16f, yawOffset: 90f))
                        .At(2.2f, c => c.Place(GroundFeatureType.Ramp, 4.4f, -2.6f, 1.6f, 0f, 0.3f, slopeDeg: 15f))
                        .At(3.0f, c => c.Place(GroundFeatureType.Rough, 8.2f, 0f, 2.6f, 2.4f, 0.08f))
                        .At(3.6f, c => c.Walk(0.5f))
                        .Say(0.3f, 9f, "LEVEL EDITOR · TOOL 6", "The player builds the level: stairs, walls, hills, rough ground and pits, on a 0.1 m heightfield.")
                        .Say(9f, 26f, "HEIGHT SCAN", "The policy feels the ground through a height scan: it climbs the stairs, then crosses rough ground.");

                case "hidden_pit":
                    return new Segment { Name = name, MaxSeconds = 14f, Setup = c => c.Clean() }
                        .At(0.4f, c => c.Place(GroundFeatureType.HiddenPit, 2.6f, 0f, 1.6f, 1.2f, 0.16f))
                        .At(1.2f, c => c.Walk(0.5f))
                        .Say(0.3f, 14f, "DECEPTIVE TERRAIN · TOOL 7", "A pit hidden under a fake floor: the height scan says flat. The floor gives way, and the world model is surprised.");

                case "risk":
                    return new Segment
                        {
                            Name = name, MaxSeconds = 22f, Setup = c => c.Clean(),
                            // stop 2 s after the risk slowdown starts (or at 9 s), short of the pit
                            Tick = (c, f) =>
                            {
                                if (c.SlowFrom < 0 && c.Risk.Slowing)
                                    c.SlowFrom = f;
                                if ((c.SlowFrom >= 0 && f == c.SlowFrom + 60) || (c.SlowFrom < 0 && f == 9 * Fps))
                                    c.Walk(0f);
                            },
                        }
                        .At(0f, c =>
                        {
                            c.M.HardMode = true;
                            c.Place(GroundFeatureType.Pit, 5.0f, 0f, 2.4f, 1.6f, 0.4f);
                            c.Place(GroundFeatureType.Box, 5.4f, 3.4f, 3.0f, 0.6f, 0.35f, yawOffset: 90f);
                            c.Place(GroundFeatureType.Stairs, 5.6f, -3.8f, 2.0f, 0f, 0.15f, steps: 3);
                            c.Ice(2.6f, -2.6f, 1.0f);
                            c.Place(GroundFeatureType.Rough, 9.5f, 0.5f, 3.0f, 2.4f, 0.1f);
                            c.Place(GroundFeatureType.Pit, -2.5f, 3.5f, 1.6f, 1.6f, 0.4f);
                            c.Place(GroundFeatureType.Box, -2.5f, -3.5f, 1.2f, 1.2f, 0.4f);
                            c.Risk.SetMode(RiskAssistMode.Privileged);
                        })
                        .At(0.4f, c => c.Walk(0.6f))
                        .At(10.0f, c => c.Risk.ToggleDangerMap())
                        .At(10.2f, c => c.View(3.4f, 42f, 0f))
                        .At(21.0f, c => c.View(DefaultZoom))
                        .Say(0.3f, 10f, "TERRAIN RISK", "A small CNN reads the ground ahead (ray-cast height + visible ice) and paints the chance of a fall. A 40 cm pit ahead: the robot slows to 0.3 m/s before it gets there.")
                        .Say(10f, 22f, "DANGER MAP", "The same network over the whole 24 × 24 m around the robot, for a 0.6 m/s walk in any direction: the deep pits and high walls stand out.");

                case "camera_ice":
                    return new Segment { Name = name, MaxSeconds = 14f, Setup = c => c.Clean() }
                        .At(0f, c =>
                        {
                            c.Ice(4.0f, 0f, 1.3f);
                            c.Risk.SetMode(RiskAssistMode.Rgb);
                        })
                        .At(0.5f, c => c.Walk(0.5f))
                        .Say(0.3f, 14f, "CAMERA ICE MODEL", "RISK: CAMERA. A 42k-parameter network finds the ice in the Go2's front camera instead of reading the level's ice map. Offline it passed; in the closed loop it did not cut falls, so it stays a demo.");

                case "pilot_map":
                    return new Segment
                        {
                            Name = name, MaxSeconds = 100f, MinSeconds = 8f,
                            Setup = c => c.Clean(),
                            Done = c => c.Pilot.Challenge != null && !c.Pilot.Challenge.Running && FinishedFor(c) > 2.5f,
                        }
                        .At(0f, c => c.StartPilot(5, 1, ClaudeApiAgent.VisionMode.Map, 3, 90f))
                        .Say(0.3f, 10f, "CLAUDE AS THE PILOT", "Claude (Haiku 5.5) drives through tools: observe, walk_to, imagine. Here it reads the level's map; its reasoning streams into the CLAUDE · LIVE card.")
                        .Say(10f, 20f, "LEVEL 5 · WALL AND PIT", "Hard mode: a 30 cm wall and a 25 cm pit lie between the robot and the goal. Claude plans waypoints around both.")
                        .Say(20f, 100f, "WORLD-MODEL SAFETY", "Every order is imagined first: if the world model predicts a fall within 1 s, the order is vetoed. A running lookahead stops the robot short of pits.");

                case "pilot_camera":
                    return new Segment
                        {
                            Name = name, MaxSeconds = 80f, MinSeconds = 8f,
                            Setup = c => c.Clean(),
                            Done = c => c.Pilot.Challenge != null && !c.Pilot.Challenge.Running && FinishedFor(c) > 2.5f,
                        }
                        .At(0f, c => c.StartPilot(2, 1, ClaudeApiAgent.VisionMode.Camera, 3, 70f))
                        .Say(0.3f, 12f, "VISION: CAMERA", "Now Claude sees only the Go2's front camera (640 × 360): no obstacle or ice lists. The card shows the picture it gets.")
                        .Say(12f, 80f, "MAP VS CAMERA", "On the ten-level ladder (3 runs per level): 22/30 runs reach the goal with the map, 15/30 with the camera. The camera mostly loses on the harder levels.");
            }
            return null;
        }

        // --- the recorder -------------------------------------------------------------------------------------------

        static Segment seg;
        static Ctx ctx;
        static bool? challengeWroteResults;
        static string dir;
        static int frame, lastFrameCount, preroll;

        /// <summary>Frames run (not captured) after the setup, so the chase camera has settled on the reset robot.</summary>
        const int PrerollFrames = 20;
        static float finishedAt = -1f;
        static string lastStatus = "idle";

        static float FinishedFor(Ctx c)
        {
            if (finishedAt < 0f)
                finishedAt = frame / (float)Fps;
            return frame / (float)Fps - finishedAt;
        }

        /// <summary>Starts recording one segment; returns "recording …" or why it cannot.</summary>
        public static string Start(string name)
        {
            if (!Application.isPlaying)
                return "enter Play mode in the Playground scene first";
            if (seg != null)
                return $"already recording {seg.Name} (frame {frame})";
            var s = Build(name);
            if (s == null)
                return $"unknown segment {name}; one of: {string.Join(", ", Order)}";
            var c = Ctx.Find(out var error);
            if (error != null)
                return error;
            dir = Path.Combine(Root, name);
            Directory.CreateDirectory(dir);
            foreach (var f in Directory.GetFiles(dir))
                File.Delete(f);
            Application.runInBackground = true;
            seg = s;
            ctx = c;
            frame = 0;
            finishedAt = -1f;
            try
            {
                seg.Setup?.Invoke(ctx);
            }
            catch (Exception e)
            {
                seg = null;
                return "setup failed: " + e;
            }
            Time.captureFramerate = Fps;
            lastFrameCount = Time.frameCount;
            preroll = PrerollFrames;
            EditorApplication.update -= Update;
            EditorApplication.update += Update;
            lastStatus = $"recording {name}";
            return lastStatus + (ctx.Notes.Count > 0 ? " · " + string.Join(" · ", ctx.Notes) : "");
        }

        public static string Status() => seg != null ? $"recording {seg.Name}: frame {frame} ({frame / (float)Fps:0.0} s)" : lastStatus;

        public static string Abort() => seg != null ? Finish("aborted") : "nothing to abort";

        static void Update()
        {
            if (seg == null)
            {
                EditorApplication.update -= Update;
                return;
            }
            if (!Application.isPlaying)
            {
                Finish("play mode ended");
                return;
            }
            if (Time.frameCount == lastFrameCount)
                return;
            lastFrameCount = Time.frameCount;
            if (preroll > 0)
            {
                preroll--;
                return;
            }
            if (seg.Cues.TryGetValue(frame, out var cues))
                foreach (var a in cues)
                {
                    try
                    {
                        a(ctx);
                    }
                    catch (Exception e)
                    {
                        ctx.Notes.Add($"cue at frame {frame} failed: {e.Message}");
                        Debug.LogException(e);
                    }
                }
            seg.Tick?.Invoke(ctx, frame);
            ScreenCapture.CaptureScreenshot(Path.Combine(dir, $"f{frame:D5}.png"));
            frame++;
            var t = frame / (float)Fps;
            if (t >= seg.MaxSeconds)
                Finish("done");
            else if (seg.Done != null && t >= seg.MinSeconds && seg.Done(ctx))
                Finish("done (round over)");
        }

        static string Finish(string why)
        {
            EditorApplication.update -= Update;
            Time.captureFramerate = 0;
            Time.timeScale = 1f;
            var s = seg;
            seg = null;
            if (s == null)
                return why;
            var ch = ctx.Pilot != null ? ctx.Pilot.Challenge : null;
            if (ch != null && ch.LastResult != null && s.Name.StartsWith("pilot", StringComparison.Ordinal))
                ctx.Notes.Add($"round: {ch.LastResult.outcome}, {ch.LastResult.time_s:0.0} s");
            var agent = ctx.Pilot != null ? ctx.Pilot.GetComponent<ClaudeApiAgent>() : null;
            if (agent != null && agent.Running)
                agent.StopRun("demo segment over");
            if (ch != null)
            {
                if (ch.Running)
                    ch.Cancel("demo segment over");
                if (challengeWroteResults.HasValue)
                    ch.WriteResults = challengeWroteResults.Value;
                challengeWroteResults = null;
            }
            if (ctx.C != null)
                ctx.C.CommandOverride = null;
            WriteCaptions(s, why);
            lastStatus = $"{s.Name}: {why}, {frame} frames ({frame / (float)Fps:0.0} s)" + (ctx.Notes.Count > 0 ? " · " + string.Join(" · ", ctx.Notes) : "");
            Debug.Log("[BMB] demo reel " + lastStatus);
            return lastStatus;
        }

        static void WriteCaptions(Segment s, string why)
        {
            var inv = CultureInfo.InvariantCulture;
            var sb = new StringBuilder();
            sb.Append("{\n");
            sb.Append($"  \"segment\": \"{s.Name}\",\n  \"fps\": {Fps},\n  \"frames\": {frame},\n  \"ended\": \"{Esc(why)}\",\n");
            sb.Append($"  \"notes\": [{string.Join(", ", ctx.Notes.ConvertAll(n => "\"" + Esc(n) + "\""))}],\n");
            sb.Append("  \"captions\": [\n");
            for (var i = 0; i < s.Captions.Count; i++)
            {
                var c = s.Captions[i];
                sb.Append(string.Format(inv, "    {{\"from\": {0:0.00}, \"to\": {1:0.00}, \"kicker\": \"{2}\", \"text\": \"{3}\"}}{4}\n",
                    c.from, c.to, Esc(c.kicker), Esc(c.text), i + 1 < s.Captions.Count ? "," : ""));
            }
            sb.Append("  ],\n  \"events\": [\n");
            var events = ctx.M.Log.Events;
            for (var i = 0; i < events.Count; i++)
                sb.Append($"    \"{Esc(events[i].ToString())}\"{(i + 1 < events.Count ? "," : "")}\n");
            sb.Append("  ]\n}\n");
            File.WriteAllText(Path.Combine(dir, "captions.json"), sb.ToString(), new UTF8Encoding(false));
        }

        static string Esc(string s) => (s ?? "").Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\n", " ");
    }
}
