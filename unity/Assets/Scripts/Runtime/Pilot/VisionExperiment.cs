using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Newtonsoft.Json;
using UnityEngine;

namespace BMB
{
    /// <summary>
    /// The MAP-vs-CAMERA experiment: the same seeded levels (<see cref="VisionLayout"/>), played by the in-game Claude agent with the map
    /// (the level's records) or with only the Go2's front camera, plus three reference pilots that need no model (blind straight line, the
    /// same with retries, and a planner that reads the map). Rounds are turn-based (the world only moves while an order runs, so a slow model is not
    /// punished by the clock) and run at <see cref="Options.TimeScale"/> times real time while an order walks. One record per run goes to
    /// <c>experiments/claude_pilot/vision/runs.jsonl</c>; the summary is rewritten at the end.
    /// </summary>
    public sealed class VisionExperiment : MonoBehaviour
    {
        public sealed class Condition
        {
            public string Name;
            /// <summary>"llm" or a scripted pilot: "straight", "straight_x3", "planner".</summary>
            public string Pilot;
            public ClaudeApiAgent.VisionMode Vision;
            /// <summary>Index into <see cref="ClaudeApiAgent.Presets"/> (0 Opus 5.5 medium, 1 Opus low, 2 Sonnet low, 3 Haiku low).</summary>
            public int Preset;

            public bool IsLlm => Pilot == "llm";
        }

        public sealed class Options
        {
            public List<Condition> Conditions = new List<Condition>();
            public int Layouts = 8;
            public int FirstSeed = 1;
            /// <summary>
            /// The ladder: levels 1-10 of <see cref="VisionLevels"/>, <see cref="SeedsPerLevel"/> seeds each (starting at
            /// <see cref="FirstSeed"/>). Null = the Gauntlet of the first experiment, <see cref="Layouts"/> seeds.
            /// </summary>
            public int[] LevelNumbers;
            public int SeedsPerLevel = 2;
            /// <summary>Write the thoughts of every run to a text file in <c>transcripts/</c>.</summary>
            public bool Transcripts = true;
            /// <summary>Log every leg of the reference planner (to find out why it failed).</summary>
            public bool LogLegs;
            public int Reps = 1;
            public float TimeLimit = 90f;
            public float TimeScale = 3f;
            /// <summary>Wall-clock cap for one run (s).</summary>
            public float RunWallLimit = 300f;
            public int MaxModelCalls = 40;
            public string OutDir;
            public string Label = "";
        }

        public sealed class RunRecord
        {
            public string condition, pilot, vision, model, effort, label;
            public int layout, rep, run;
            /// <summary>1-10 on the ladder, 0 for the plain Gauntlet.</summary>
            public int level;
            public string outcome;
            public bool success;
            public double score, sim_time_s, wall_s, start_distance, final_distance;
            public int falls, orders, vetoes, halts, alarms;
            public int model_calls;
            public long input_tokens, cache_read_tokens, output_tokens;
            public double avg_model_turn_s, first_token_s;
            public Dictionary<string, int> tool_calls;
            public string error;
            public bool hard_mode;
            public int events_scripted, events_fired;
            public string layout_description;
            public string wall_time;
        }

        public static Condition Llm(string name, ClaudeApiAgent.VisionMode vision, int preset) =>
            new Condition { Name = name, Pilot = "llm", Vision = vision, Preset = preset };

        /// <summary>Reference pilots that need no model: blind straight line, the same with up to 3 tries, and the map planner.</summary>
        public static List<Condition> Baselines() => new List<Condition>
        {
            new Condition { Name = "straight", Pilot = "straight" },
            new Condition { Name = "straight_x3", Pilot = "straight_x3" },
            new Condition { Name = "planner", Pilot = "planner" },
        };

        public static string DefaultOutDir => Path.Combine(RepoPaths.RepoRoot, "experiments", "claude_pilot", "vision");

        public bool Running { get; private set; }
        public string Status { get; private set; } = "idle";
        public readonly List<RunRecord> Records = new List<RunRecord>();
        public string SummaryPath { get; private set; }

        ClaudePilot pilot;
        Options options;
        bool savedHardMode;
        bool scriptedRunning;
        float savedTimeScale = 1f;
        bool savedBackground;

        public static VisionExperiment Begin(ClaudePilot pilot, Options options)
        {
            var e = pilot.GetComponent<VisionExperiment>();
            if (e != null && e.Running)
                return e;
            e ??= pilot.gameObject.AddComponent<VisionExperiment>();
            e.pilot = pilot;
            e.options = options;
            e.options.OutDir ??= DefaultOutDir;
            e.StartCoroutine(e.RunAll());
            return e;
        }

        public void Cancel()
        {
            StopAllCoroutines();
            Finish("cancelled");
        }

        // --- the schedule ---------------------------------------------------------------------------------------

        IEnumerator RunAll()
        {
            Running = true;
            Records.Clear();
            savedTimeScale = Time.timeScale;
            savedBackground = Application.runInBackground;
            savedHardMode = pilot.Manager != null && pilot.Manager.HardMode;
            Application.runInBackground = true;
            Directory.CreateDirectory(options.OutDir);
            var ch = pilot.Challenge;
            ch.WriteResults = false;
            ch.RunTimeScale = options.TimeScale;
            var plan = new List<(int level, int seed)>();
            if (options.LevelNumbers != null)
                foreach (var level in options.LevelNumbers)
                    for (var s = 0; s < options.SeedsPerLevel; s++)
                        plan.Add((level, options.FirstSeed + s));
            else
                for (var l = 0; l < options.Layouts; l++)
                    plan.Add((0, options.FirstSeed + l));
            var total = plan.Count * options.Reps * options.Conditions.Count;
            var n = 0;
            // conditions of a layout run back to back, so a drift in the world would hit them alike
            for (var rep = 0; rep < options.Reps; rep++)
                for (var l = 0; l < plan.Count; l++)
                    foreach (var cond in options.Conditions.OrderBy(c => (c.Name.GetHashCode() ^ (l * 31 + rep)) & 0xFF))
                    {
                        Status = $"run {++n}/{total}: {cond.Name}, {(plan[l].level > 0 ? "level " + plan[l].level + ", " : "")}layout {plan[l].seed}, rep {rep + 1}";
                        yield return RunOne(cond, plan[l].level, plan[l].seed, rep, n);
                    }
            Finish("done");
        }

        void Finish(string why)
        {
            Time.timeScale = savedTimeScale <= 0f ? 1f : savedTimeScale;
            Application.runInBackground = savedBackground;
            if (pilot != null && pilot.Manager != null)
                pilot.Manager.HardMode = savedHardMode;
            if (pilot != null && pilot.Challenge != null)
                pilot.Challenge.RunTimeScale = 1f;
            Running = false;
            Status = why;
            SummaryPath = Path.Combine(options.OutDir, "summary.md");
            File.WriteAllText(SummaryPath, Summarize(Records, options));
            Debug.Log($"[BMB] vision experiment {why}: {Records.Count} runs, summary at {SummaryPath}");
        }

        IEnumerator RunOne(Condition cond, int level, int layoutSeed, int rep, int runNumber)
        {
            var c = pilot.Controller;
            var m = pilot.Manager;
            var ch = pilot.Challenge;
            var agent = ClaudeApiAgent.For(pilot);
            var layout = level > 0 ? VisionLevels.Make(level, layoutSeed) : VisionLayout.Make(layoutSeed);
            var rec = new RunRecord
            {
                condition = cond.Name, pilot = cond.Pilot, level = level, layout = layoutSeed, rep = rep, run = runNumber, label = options.Label,
                vision = cond.IsLlm ? cond.Vision.ToString().ToLowerInvariant() : "-", layout_description = layout.Describe(),
                wall_time = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss"),
            };
            if (cond.IsLlm)
            {
                agent.SetPreset(cond.Preset);
                agent.Vision = cond.Vision;
                agent.MaxCalls = options.MaxModelCalls;
                rec.model = agent.Model;
                rec.effort = agent.Effort;
            }

            // a clean start: nothing running, the robot at its spawn, the level rebuilt
            if (agent.Running)
                agent.StopRun("next run");
            if (ch.Running)
                ch.Cancel("next run");
            if (pilot.Engaged)
                pilot.Release();
            Time.timeScale = 1f;
            c.ResetRobot();
            yield return new WaitForSecondsRealtime(0.8f);
            var pose = PilotPose.Of(c);
            m.HardMode = layout.HardMode;
            rec.hard_mode = layout.HardMode;
            rec.events_scripted = layout.Events.Count;
            layout.Apply(m, c.Body.BasePosition, c.Body.BaseRotation * Vector3.forward);
            yield return new WaitForSecondsRealtime(0.3f);
            var goal = layout.GoalWorld(pose.Position, pose.Yaw);
            ch.Begin(goal, null, options.TimeLimit, turnBased: true);
            var wall0 = Time.realtimeSinceStartup;
            firedEvents = 0;
            if (layout.Events.Count > 0)
                StartCoroutine(FireEvents(layout, pose, ch));

            if (cond.IsLlm)
            {
                if (!agent.StartRun($"A round is running. Get the robot to the goal at ({goal.x:0.0}, {goal.y:0.0}) before time runs out. Start with robot_observe."))
                    rec.error = agent.LastError;
            }
            else
            {
                scriptedRunning = true;
                StartCoroutine(Scripted(cond.Pilot, layout, goal, pose));
            }

            while ((agent.Running || scriptedRunning) && ch.Running && Time.realtimeSinceStartup - wall0 < options.RunWallLimit)
                yield return null;

            var timedOut = ch.Running && Time.realtimeSinceStartup - wall0 >= options.RunWallLimit;
            if (agent.Running)
                agent.StopRun(timedOut ? "wall-clock limit" : "round ended");
            scriptedRunning = false;
            var ended = ch.Running ? "agent_gave_up" : null;
            if (ch.Running)
                ch.Cancel(timedOut ? "wall-clock limit" : "the pilot stopped before the round ended");
            Time.timeScale = 1f;

            var r = ch.LastResult;
            rec.wall_s = Math.Round(Time.realtimeSinceStartup - wall0, 1);
            rec.events_fired = firedEvents;
            rec.outcome = timedOut ? "wall_timeout" : ended ?? r?.outcome ?? "none";
            rec.success = r != null && r.success;
            rec.score = r?.score ?? 0;
            rec.sim_time_s = r?.time_s ?? 0;
            rec.start_distance = r?.start_distance ?? 0;
            rec.final_distance = r?.final_distance ?? 0;
            rec.falls = r?.falls ?? 0;
            rec.orders = r?.orders ?? 0;
            rec.vetoes = r?.vetoes ?? 0;
            rec.halts = r?.halts ?? 0;
            rec.alarms = r?.alarms ?? 0;
            if (cond.IsLlm)
            {
                rec.model_calls = agent.Calls;
                rec.input_tokens = agent.TotalInputTokens;
                rec.cache_read_tokens = agent.TotalCacheReadTokens;
                rec.output_tokens = agent.TotalOutputTokens;
                rec.avg_model_turn_s = Math.Round(PilotThoughts.Instance.AverageModelSeconds, 2);
                rec.first_token_s = Math.Round(PilotThoughts.Instance.AverageFirstTokenSeconds, 2);
                rec.tool_calls = new Dictionary<string, int>(agent.ToolCalls);
                rec.error ??= agent.LastError;
            }
            Records.Add(rec);
            File.AppendAllText(Path.Combine(options.OutDir, "runs.jsonl"), JsonConvert.SerializeObject(rec, Formatting.None) + "\n");
            if (options.Transcripts && cond.IsLlm)
                WriteTranscript(rec);
        }

        static string Safe(string s) => new string(s.Select(ch => char.IsLetterOrDigit(ch) ? ch : '_').ToArray());

        /// <summary>The run's reasoning, orders and results as text, for reading the failures afterwards.</summary>
        void WriteTranscript(RunRecord rec)
        {
            var dir = Path.Combine(options.OutDir, "transcripts");
            Directory.CreateDirectory(dir);
            var sb = new StringBuilder();
            sb.AppendLine($"# run {rec.run}: {rec.condition} | {(rec.level > 0 ? $"level {rec.level} " : "")}layout {rec.layout} rep {rec.rep + 1}");
            sb.AppendLine($"# {rec.layout_description}");
            sb.AppendLine($"# outcome {rec.outcome}, success {rec.success}, score {rec.score:0}, falls {rec.falls}, orders {rec.orders}, vetoes {rec.vetoes}, halts {rec.halts}, alarms {rec.alarms}, calls {rec.model_calls}, sim {rec.sim_time_s:0} s, wall {rec.wall_s:0} s");
            sb.AppendLine();
            foreach (var e in PilotThoughts.Instance.Entries)
                sb.AppendLine($"[{e.Kind.ToString().ToUpperInvariant(),-6}] {e.Text.Replace("\n", " ")}");
            File.WriteAllText(Path.Combine(dir, $"{rec.run:000}_{Safe(rec.condition)}_{(rec.level > 0 ? "L" + rec.level + "_" : "")}s{rec.layout}_r{rec.rep + 1}.txt"), sb.ToString());
        }

        // --- the reference pilots (no model) ---------------------------------------------------------------------

        IEnumerator Scripted(string kind, VisionLayout layout, Vector2 goal, PilotPose startPose)
        {
            var tb = pilot.Toolbox;
            var ch = pilot.Challenge;
            IEnumerator Leg(Vector2 target, Action<PilotActionResult> done)
            {
                var issued = tb.WalkTo(target.x, target.y, 0.7f, kind);
                if (!issued.accepted)
                {
                    done(issued);
                    yield break;
                }
                var w = tb.BeginWait(12f);
                var wall = Time.realtimeSinceStartup;
                while (!tb.Settled(w) && Time.realtimeSinceStartup - wall < 90f)
                    yield return null;
                done(tb.Conclude(w, issued));
            }

            switch (kind)
            {
                case "straight":
                case "straight_x3":
                {
                    var tries = kind == "straight" ? 1 : 3;
                    for (var i = 0; i < tries && ch.Running; i++)
                    {
                        PilotActionResult res = null;
                        yield return Leg(goal, r => res = r);
                        if (res == null || res.outcome == "arrived")
                            break;
                    }
                    break;
                }
                case "planner":
                {
                    var route = layout.PlanRoute();
                    if (route == null)
                        break;
                    // a disturbance or an alarm interrupts a leg: ask again (3 times); a fall resets the robot to the start: walk the route again
                    for (var restart = 0; restart < 3 && ch.Running; restart++)
                    {
                        var fell = false;
                        foreach (var local in VisionLayout.Waypoints(route, 6))
                        {
                            if (!ch.Running || fell)
                                break;
                            var target = startPose.Position + VisionLayout.Rotate(local, startPose.Yaw);
                            for (var attempt = 0; attempt < 3 && ch.Running; attempt++)
                            {
                                PilotActionResult res = null;
                                yield return Leg(target, r => res = r);
                                var outcome = res?.outcome ?? "none";
                                if (options.LogLegs)
                                    Debug.Log($"[BMB] planner leg to ({local.x:0.0}, {local.y:0.0}) attempt {attempt}: {outcome} - {res?.detail} (t {ch.Elapsed:0.0} s)");
                                if (outcome == "arrived" || outcome == "done")
                                    break;
                                if (outcome == "fell" || outcome == "reset")
                                {
                                    fell = true;
                                    break;
                                }
                                if (outcome != "disturbed" && outcome != "alarm" && outcome != "max_wait" && outcome != "halted")
                                    break;
                            }
                        }
                        if (!fell)
                            break;
                    }
                    break;
                }
            }
            scriptedRunning = false;
        }

        // --- the player's scripted disturbances ----------------------------------------------------------------------

        int firedEvents;

        IEnumerator FireEvents(VisionLayout layout, PilotPose start, PilotChallenge ch)
        {
            var fired = new bool[layout.Events.Count];
            var dir = layout.Goal.normalized;
            while (ch.Running)
            {
                var pose = PilotPose.Of(pilot.Controller);
                var progress = Vector2.Dot(VisionLayout.Rotate(pose.Position - start.Position, -start.Yaw), dir);
                for (var i = 0; i < fired.Length; i++)
                {
                    var e = layout.Events[i];
                    if (fired[i] || !(e.ByTime ? ch.Elapsed >= e.At : progress >= e.At))
                        continue;
                    fired[i] = true;
                    firedEvents++;
                    Fire(e, start);
                }
                yield return null;
            }
        }

        void Fire(VisionLayout.ScriptEvent e, PilotPose start)
        {
            var m = pilot.Manager;
            var c = pilot.Controller;
            switch (e.Kind)
            {
                case VisionLayout.EventKind.Push:
                    m.Push(VisionLayout.Rotate(e.Vec, start.Yaw));
                    break;
                case VisionLayout.EventKind.Payload:
                    m.SetPayload(e.Value, Vector3.zero);
                    break;
                case VisionLayout.EventKind.Friction:
                    m.SetGlobalFriction(e.Value);
                    break;
                case VisionLayout.EventKind.Ball:
                {
                    // from the side, 3.5 m away and 0.6 m up, aimed a little ahead of where the robot is going
                    var side = VisionLayout.Rotate(new Vector2(0f, Mathf.Sign(e.Vec.y) * 3.5f), start.Yaw);
                    var origin = c.Body.BasePosition + IsaacFrame.PolarFromIsaac(new Vector3(side.x, side.y, 0f)) + Vector3.up * 0.3f;
                    var target = c.Body.BasePosition + c.Body.BaseComLinearVelocity * 0.7f;
                    m.ThrowBall(origin, DisturbanceManager.AimVelocity(origin, target, e.Vec.x), e.Value);
                    break;
                }
                case VisionLayout.EventKind.Tug:
                    StartCoroutine(Tug(VisionLayout.Rotate(e.Vec, start.Yaw), e.Seconds));
                    break;
            }
        }

        IEnumerator Tug(Vector2 forceIsaac, float seconds)
        {
            var m = pilot.Manager;
            var c = pilot.Controller;
            var force = IsaacFrame.PolarFromIsaac(new Vector3(forceIsaac.x, forceIsaac.y, 0f));
            m.Record("drag", $"pulled the body for {seconds:0.0} s, {forceIsaac.magnitude:0} N", forceIsaac.magnitude > m.Range(Quantity.DragForce).y);
            var t = 0f;
            while (t < seconds)
            {
                m.ApplyDragForce(c.Body.Root, c.Body.BasePosition, force, out _);
                t += Time.fixedDeltaTime;
                yield return new WaitForFixedUpdate();
            }
        }

        // --- the summary -------------------------------------------------------------------------------------------

        /// <summary>95 % Wilson interval for k successes in n trials.</summary>
        public static (double lo, double hi) Wilson(int k, int n)
        {
            if (n == 0)
                return (0, 1);
            const double z = 1.96;
            var p = (double)k / n;
            var denom = 1 + z * z / n;
            var centre = (p + z * z / (2 * n)) / denom;
            var half = z * Math.Sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / denom;
            return (Math.Max(0, centre - half), Math.Min(1, centre + half));
        }

        public static string Summarize(IReadOnlyList<RunRecord> records, Options o)
        {
            var sb = new StringBuilder();
            sb.AppendLine("# Vision experiment: MAP vs CAMERA").AppendLine();
            sb.AppendLine($"{records.Count} runs; layouts {o?.FirstSeed}..{(o != null ? o.FirstSeed + o.Layouts - 1 : 0)}, {o?.Reps} rep(s); turn-based rounds of {o?.TimeLimit:0} s; label `{o?.Label}`.").AppendLine();
            sb.AppendLine("| condition | runs | success (95 % CI) | mean score | falls / run | orders / run | vetoes+halts / run | sim s (successes) |");
            sb.AppendLine("|---|---:|---|---:|---:|---:|---:|---:|");
            foreach (var g in records.GroupBy(r => r.condition))
            {
                var n = g.Count();
                var k = g.Count(r => r.success);
                var (lo, hi) = Wilson(k, n);
                var times = g.Where(r => r.success).Select(r => r.sim_time_s).ToList();
                sb.AppendLine($"| {g.Key} | {n} | {k}/{n} = {100.0 * k / n:0} % ({100 * lo:0}-{100 * hi:0}) | {g.Average(r => r.score):0} | {g.Average(r => r.falls):0.00} | " +
                              $"{g.Average(r => r.orders):0.0} | {g.Average(r => r.vetoes + r.halts):0.0} | {(times.Count > 0 ? times.Average().ToString("0") : "-")} |");
            }
            var llm = records.Where(r => r.pilot == "llm").GroupBy(r => r.condition).ToList();
            if (llm.Count > 0)
            {
                sb.AppendLine().AppendLine("Model use (LLM conditions):").AppendLine();
                sb.AppendLine("| condition | model | effort | calls / run | input tok / run | cache-read tok / run | output tok / run | model turn s | first token s | wall s / run |");
                sb.AppendLine("|---|---|---|---:|---:|---:|---:|---:|---:|---:|");
                foreach (var g in llm)
                    sb.AppendLine($"| {g.Key} | {g.First().model} | {g.First().effort} | {g.Average(r => r.model_calls):0.0} | {g.Average(r => r.input_tokens):0} | {g.Average(r => r.cache_read_tokens):0} | " +
                                  $"{g.Average(r => r.output_tokens):0} | {g.Average(r => r.avg_model_turn_s):0.0} | {g.Average(r => r.first_token_s):0.00} | {g.Average(r => r.wall_s):0} |");
            }
            sb.AppendLine().AppendLine("Per layout (successes over reps):").AppendLine();
            var names = records.Select(r => r.condition).Distinct().ToList();
            sb.AppendLine("| layout | " + string.Join(" | ", names) + " |");
            sb.AppendLine("|---|" + string.Join("|", names.Select(_ => "---:")) + "|");
            foreach (var l in records.Select(r => r.layout).Distinct().OrderBy(x => x))
                sb.AppendLine($"| {l} | " + string.Join(" | ", names.Select(nm =>
                {
                    var rs = records.Where(r => r.layout == l && r.condition == nm).ToList();
                    return rs.Count == 0 ? "-" : $"{rs.Count(r => r.success)}/{rs.Count}";
                })) + " |");
            if (records.Any(r => r.level > 0))
            {
                sb.AppendLine().AppendLine("Per level (successes / runs; mean score):").AppendLine();
                var names2 = records.Select(r => r.condition).Distinct().ToList();
                sb.AppendLine("| level | " + string.Join(" | ", names2) + " |");
                sb.AppendLine("|---|" + string.Join("|", names2.Select(_ => "---:")) + "|");
                foreach (var lv in records.Where(r => r.level > 0).Select(r => r.level).Distinct().OrderBy(x => x))
                    sb.AppendLine($"| {VisionLevels.Title(lv)} | " + string.Join(" | ", names2.Select(nm =>
                    {
                        var rs = records.Where(r => r.level == lv && r.condition == nm).ToList();
                        return rs.Count == 0 ? "-" : $"{rs.Count(r => r.success)}/{rs.Count}; {rs.Average(r => r.score):0}";
                    })) + " |");
            }
            sb.AppendLine().AppendLine("Outcomes:").AppendLine();
            foreach (var g in records.GroupBy(r => r.condition))
                sb.AppendLine($"- {g.Key}: " + string.Join(", ", g.GroupBy(r => r.outcome).OrderByDescending(x => x.Count()).Select(x => $"{x.Key} {x.Count()}")));
            var errors = records.Where(r => !string.IsNullOrEmpty(r.error)).ToList();
            if (errors.Count > 0)
                sb.AppendLine().AppendLine($"{errors.Count} run(s) reported an error, first: {errors[0].error}");
            return sb.ToString();
        }
    }
}
