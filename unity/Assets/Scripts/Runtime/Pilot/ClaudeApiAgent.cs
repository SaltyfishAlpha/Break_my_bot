using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace BMB
{
    /// <summary>
    /// Route B: Claude flies the Go2 from inside the game. The same <see cref="PilotToolbox"/> as the MCP tools, called straight
    /// from the Messages API stream: no MCP server and no bridge in between, so the player watches the model's reasoning arrive
    /// token by token in the CLAUDE · LIVE card (<see cref="PilotThoughts"/>) and the only waits are the model's own.
    ///
    /// How the time is spent (measured, see experiments/claude_pilot/README.md): an MCP call round trip is 12-20 ms; a turn is
    /// the model's thinking and writing. So the levers are on the model side: the streamed first token (shown on the HUD),
    /// the effort level, a smaller model, and prompt caching of the growing conversation (a top-level cache_control, the system
    /// prompt and tools never change, history is append-only, so every turn reads the prefix from the cache).
    ///
    /// The API key is read from ANTHROPIC_API_KEY, or the first line of ~/.anthropic/api_key; it is never stored in the project.
    /// </summary>
    public sealed class ClaudeApiAgent : MonoBehaviour
    {
        public const string DefaultModel = "claude-opus-5-5";
        public const string DefaultBaseUrl = "https://api.anthropic.com";

        [SerializeField] string model = DefaultModel;
        [Tooltip("output_config.effort: low (fastest) | medium | high | xhigh | max. Opus 5.5 defaults to medium")]
        [SerializeField] string effort = "medium";
        [SerializeField] int maxTokens = 16000;
        [Tooltip("Model calls per run (a budget, like the RoboDojo harness)")]
        [SerializeField] int maxCalls = 80;
        [Tooltip("Server-side refusal fallback (beta server-side-fallback-2026-07-01, fallbacks: default)")]
        [SerializeField] bool serverFallbacks = true;
        [Tooltip("Empty = ANTHROPIC_BASE_URL or https://api.anthropic.com")]
        [SerializeField] string baseUrl = "";

        /// <summary>Speed / quality presets the HUD cycles through (model, effort). The default stays Opus 5.5.</summary>
        public static readonly (string label, string model, string effort)[] Presets =
        {
            ("OPUS 5.5 · MEDIUM", "claude-opus-5-5", "medium"),
            ("OPUS 5.5 · LOW", "claude-opus-5-5", "low"),
            ("SONNET 5.5 · LOW", "claude-sonnet-5-5", "low"),
            ("HAIKU 5.5 · LOW", "claude-haiku-5-5", "low"),
        };

        public enum VisionMode
        {
            /// <summary>The robot's front camera is the only eye: no obstacle or ice lists, a picture with every result.</summary>
            Camera,
            /// <summary>The level's own records: obstacles and ice patches listed within 8 m (the privileged map). No picture.</summary>
            Map,
        }

        /// <summary>Camera (default) or the privileged map; fixed during a run.</summary>
        public VisionMode Vision { get; set; } = VisionMode.Camera;

        public void ToggleVision()
        {
            if (!Running)
                Vision = Vision == VisionMode.Camera ? VisionMode.Map : VisionMode.Camera;
        }

        /// <summary>Tests replace the camera.</summary>
        public IPilotEyes EyesOverride { get; set; }
        IPilotEyes eyes;

        public int PresetIndex { get; private set; }

        public string PresetLabel => Presets[PresetIndex].label;

        public void SetPreset(int index)
        {
            if (Running)
                return;
            PresetIndex = Mathf.Clamp(index, 0, Presets.Length - 1);
            model = Presets[PresetIndex].model;
            effort = Presets[PresetIndex].effort;
        }

        /// <summary>Next preset (not while a run is going: the model must not change mid-conversation).</summary>
        public void CyclePreset()
        {
            if (Running)
                return;
            PresetIndex = (PresetIndex + 1) % Presets.Length;
            model = Presets[PresetIndex].model;
            effort = Presets[PresetIndex].effort;
        }

        /// <summary>The server-side refusal fallback exists for Opus, Sonnet and Fable; Haiku 5.5 has none.</summary>
        public bool UsesFallbacks => serverFallbacks && !model.StartsWith("claude-haiku", StringComparison.Ordinal);

        public string Model { get => model; set => model = value; }
        public string Effort { get => effort; set => effort = value; }
        public int MaxCalls { get => maxCalls; set => maxCalls = value; }
        public bool ServerFallbacks { get => serverFallbacks; set => serverFallbacks = value; }
        public string BaseUrl
        {
            get => string.IsNullOrEmpty(baseUrl) ? (Environment.GetEnvironmentVariable("ANTHROPIC_BASE_URL") ?? DefaultBaseUrl) : baseUrl;
            set => baseUrl = value;
        }

        /// <summary>Tests and the mock server replace the HTTPS transport.</summary>
        public IClaudeTransport TransportOverride { get; set; }

        public bool Running { get; private set; }
        public int Calls { get; private set; }
        public string LastError { get; private set; }
        public int CacheReadTokens { get; private set; }
        public int InputTokens { get; private set; }
        /// <summary>Totals over the run (usage of every call): uncached input, cache reads, output.</summary>
        public long TotalInputTokens { get; private set; }
        public long TotalCacheReadTokens { get; private set; }
        public long TotalOutputTokens { get; private set; }
        public readonly Dictionary<string, int> ToolCalls = new Dictionary<string, int>();

        ClaudePilot pilot;
        Coroutine run;
        readonly JArray messages = new JArray();

        public static string ResolveKey()
        {
            var key = Environment.GetEnvironmentVariable("ANTHROPIC_API_KEY");
            if (!string.IsNullOrWhiteSpace(key))
                return key.Trim();
            try
            {
                var path = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".anthropic", "api_key");
                if (File.Exists(path))
                    return File.ReadAllLines(path)[0].Trim();
            }
            catch (Exception) { /* no key file */ }
            return null;
        }

        public static ClaudeApiAgent For(ClaudePilot pilot)
        {
            var a = pilot.GetComponent<ClaudeApiAgent>();
            return a != null ? a : pilot.gameObject.AddComponent<ClaudeApiAgent>();
        }

        // --- control --------------------------------------------------------------------------------------------

        /// <summary>Starts a run (a new conversation) with the player's instruction; false (with <see cref="LastError"/>) if it cannot start.</summary>
        public bool StartRun(string task = null)
        {
            if (!Prepare(task))
                return false;
            run = StartCoroutine(Loop());
            return true;
        }

        /// <summary>Sets a run up and returns its loop without starting a coroutine: tests step it by hand. Null if it cannot start.</summary>
        public IEnumerator BeginByHand(string task = null) => Prepare(task) ? Loop() : null;

        bool Prepare(string task)
        {
            if (Running)
                return false;
            pilot = ClaudePilot.Active != null ? ClaudePilot.Active : FindFirstObjectByType<ClaudePilot>();
            if (pilot == null || pilot.Controller == null || !pilot.Controller.Initialized)
                return Fail("no running pilot: enter Play mode in the Playground scene");
            if (TransportOverride == null && string.IsNullOrEmpty(ResolveKey()))
                return Fail("no API key: set the ANTHROPIC_API_KEY environment variable before starting Unity, or put the key in ~/.anthropic/api_key");
            LastError = null;
            Calls = 0;
            TotalInputTokens = TotalCacheReadTokens = TotalOutputTokens = 0;
            ToolCalls.Clear();
            pilot.Toolbox.ClearPending();
            messages.Clear();
            var t = PilotThoughts.Instance;
            t.Clear();
            pilot.CameraOnly = Vision == VisionMode.Camera;
            eyes = pilot.CameraOnly ? (EyesOverride ?? new RgbCameraEyes(pilot.Controller)) : null;
            t.Source = $"API · {model} · {effort} · {(pilot.CameraOnly ? "camera" : "map")}";
            t.Add(ThoughtKind.Event, $"Claude ({model}, effort {effort}) takes the controls");
            messages.Add(new JObject { ["role"] = "user", ["content"] = task ?? DefaultTask(pilot) });
            Running = true;
            return true;
        }

        public void StopRun(string why = "stopped by the player")
        {
            if (!Running)
                return;
            if (run != null)
                StopCoroutine(run);
            Finish(why);
        }

        void OnDisable()
        {
            if (Running)
                StopRun("scene stopped");
        }

        bool Fail(string why)
        {
            LastError = why;
            PilotThoughts.Instance.Add(ThoughtKind.Error, why);
            return false;
        }

        void Finish(string why)
        {
            Running = false;
            run = null;
            if (pilot != null)
                pilot.CameraOnly = false;
            eyes?.Dispose();
            eyes = null;
            PilotThoughts.Instance.Add(ThoughtKind.Event, $"Run ended: {why} ({Calls} model calls)");
            PilotThoughts.Instance.GoIdle();
        }

        static string DefaultTask(ClaudePilot p)
        {
            var round = p.Challenge;
            return round != null && round.Running
                ? "A round is running. Get the robot to the goal before time runs out. Start with robot_observe."
                : "No round is running. Start one with challenge_start (random goal), then get the robot to the goal.";
        }

        // --- the loop -------------------------------------------------------------------------------------------

        IEnumerator Loop()
        {
            var thoughts = PilotThoughts.Instance;
            var transport = TransportOverride ?? new UnityWebRequestTransport(BaseUrl, ResolveKey(), UsesFallbacks);
            var nudges = 0;
            var retries = 0;
            while (Calls < maxCalls)
            {
                var acc = new ClaudeStreamAccumulator(thoughts);
                long failedStatus = 0;
                string failedMessage = null;
                Calls++;
                thoughts.RequestSent();
                yield return transport.Send(BuildRequest(), acc.OnEvent, (status, message) => { failedStatus = status; failedMessage = message; });

                if (failedMessage == null && acc.Error != null)
                    failedMessage = acc.Error;
                if (failedMessage != null)
                {
                    var transient = failedStatus == 429 || failedStatus >= 500 || failedStatus == 0 || (acc.Error != null && acc.Error.Contains("overloaded"));
                    if (transient && retries < 3)
                    {
                        retries++;
                        Calls--;
                        thoughts.Add(ThoughtKind.Error, $"{failedMessage} — retry {retries}/3");
                        yield return new WaitForSecondsRealtime(1.5f * retries);
                        continue;
                    }
                    LastError = failedMessage;
                    thoughts.Add(ThoughtKind.Error, failedMessage);
                    Finish("request failed");
                    yield break;
                }
                retries = 0;
                InputTokens = acc.InputTokens;
                CacheReadTokens = acc.CacheReadTokens;
                TotalInputTokens += acc.InputTokens;
                TotalCacheReadTokens += acc.CacheReadTokens;
                TotalOutputTokens += acc.OutputTokens;
                thoughts.StreamFinished(acc.OutputTokens);

                if (acc.StopReason == "refusal")
                {
                    thoughts.Add(ThoughtKind.Error, $"The model declined this request{(acc.StopCategory != null ? $" ({acc.StopCategory})" : "")}");
                    Finish("refusal");
                    yield break;
                }
                if (acc.StopReason == "max_tokens")
                {
                    thoughts.Add(ThoughtKind.Error, "The reply hit max_tokens before it finished");
                    Finish("max_tokens");
                    yield break;
                }

                // the assistant turn goes into the history exactly as received (thinking blocks with their signatures)
                messages.Add(new JObject { ["role"] = "assistant", ["content"] = acc.Content });
                var uses = acc.ToolUses();
                if (uses.Count == 0)
                {
                    var round = pilot.Challenge;
                    if (round != null && round.Running && nudges < 2)
                    {
                        nudges++;
                        messages.Add(new JObject { ["role"] = "user", ["content"] = $"The round is still running ({round.TimeLeft:0} s left). Keep going: call a tool." });
                        continue;
                    }
                    Finish("the model finished");
                    yield break;
                }
                nudges = 0;

                // every tool_use gets its tool_result, all in one user message
                var results = new JArray();
                foreach (var use in uses)
                {
                    var id = (string)use["id"];
                    var name = (string)use["name"];
                    ToolCalls[name] = (ToolCalls.TryGetValue(name, out var n) ? n : 0) + 1;
                    var outcome = new ToolOutcome();
                    thoughts.ToolStarted();
                    if (acc.InvalidToolCalls.Contains(id))
                        outcome.Set("INVALID_JSON: the tool input was cut off or was not valid JSON; call the tool again with a complete input", true);
                    else
                        yield return ExecuteTool(name, (JObject)use["input"], outcome);
                    // camera mode: what the robot sees now goes back with every observation and order result
                    byte[] jpeg = null;
                    if (eyes != null && !outcome.IsError && ShowsTheView(name))
                    {
                        jpeg = eyes.CaptureJpeg();
                        thoughts.SetView(jpeg, $"call {Calls} · {name}");
                    }
                    thoughts.ToolFinished();
                    thoughts.Add(outcome.IsError ? ThoughtKind.Error : ThoughtKind.Result, outcome.Summary + (jpeg != null ? $"  [+ camera image, {jpeg.Length / 1024} KB]" : ""));
                    results.Add(new JObject
                    {
                        ["type"] = "tool_result",
                        ["tool_use_id"] = id,
                        ["content"] = jpeg == null ? (JToken)outcome.Content : new JArray
                        {
                            new JObject { ["type"] = "text", ["text"] = outcome.Content },
                            new JObject
                            {
                                ["type"] = "image",
                                ["source"] = new JObject { ["type"] = "base64", ["media_type"] = "image/jpeg", ["data"] = Convert.ToBase64String(jpeg) },
                            },
                        },
                        ["is_error"] = outcome.IsError,
                    });
                }
                messages.Add(new JObject { ["role"] = "user", ["content"] = results });
            }
            Finish("call budget used");
        }

        static bool ShowsTheView(string tool) => tool is "robot_observe" or "robot_walk_to" or "robot_move" or "robot_stop" or "robot_wait";

        JObject BuildRequest()
        {
            var camera = pilot != null && pilot.CameraOnly;
            var body = new JObject
            {
                ["model"] = model,
                ["max_tokens"] = maxTokens,
                ["stream"] = true,
                ["cache_control"] = new JObject { ["type"] = "ephemeral" },
                ["system"] = camera ? SystemPrompt + CameraPrompt : SystemPrompt,
                ["thinking"] = new JObject { ["type"] = "adaptive", ["display"] = "summarized" },
                ["output_config"] = new JObject { ["effort"] = effort },
                ["tools"] = (camera ? ToolsCamera : Tools).DeepClone(),
                ["messages"] = messages,
            };
            if (UsesFallbacks)
                body["fallbacks"] = "default";
            return body;
        }

        // --- tools ----------------------------------------------------------------------------------------------

        sealed class ToolOutcome
        {
            public string Content = "";
            public bool IsError;
            public string Summary = "";

            public void Set(string content, bool isError, string summary = null)
            {
                Content = content;
                IsError = isError;
                Summary = summary ?? content;
            }
        }

        static readonly JsonSerializerSettings Json = new JsonSerializerSettings { NullValueHandling = NullValueHandling.Ignore };

        static float? F(JObject p, string key)
        {
            var t = p?[key];
            if (t == null || t.Type == JTokenType.Null)
                return null;
            return t.Type is JTokenType.Float or JTokenType.Integer ? t.Value<float>()
                : float.TryParse(t.ToString(), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var v) ? v : float.NaN;
        }

        static string S(JObject p, string key) => p?[key]?.Type == JTokenType.String ? (string)p[key] : null;

        static void FromResult(ToolOutcome o, PilotActionResult r) =>
            o.Set(JsonConvert.SerializeObject(r, Json), !r.accepted, $"{r.outcome}: {r.detail}");

        IEnumerator ExecuteTool(string name, JObject p, ToolOutcome o)
        {
            var tb = pilot.Toolbox;
            switch (name)
            {
                case "robot_observe":
                    o.Set(JsonConvert.SerializeObject(tb.Observe(), Json), false, "observation");
                    yield break;
                case "challenge_status":
                {
                    var s = tb.ChallengeStatus();
                    o.Set(s == null ? "no challenge in this scene" : JsonConvert.SerializeObject(s, Json), s == null, s == null ? "no challenge" : (s.running ? "round running" : "no round running"));
                    yield break;
                }
                case "challenge_start":
                {
                    var s = tb.StartChallenge(F(p, "goal_x"), F(p, "goal_y"), F(p, "seed") is float sf && float.IsFinite(sf) ? Mathf.RoundToInt(sf) : (int?)null,
                                              F(p, "time_limit_s") ?? PilotChallenge.DefaultTimeLimit, p?["turn_based"]?.Type == JTokenType.Boolean && (bool)p["turn_based"], out var why);
                    o.Set(s == null ? why : JsonConvert.SerializeObject(s, Json), s == null, s == null ? why : $"round {s.round}: goal at ({s.goal_x}, {s.goal_y}), {s.distance} m away, {s.time_limit_s} s");
                    yield break;
                }
                case "robot_imagine":
                {
                    var seconds = F(p, "seconds") ?? 2f;
                    PilotActionResult r;
                    if (F(p, "x") != null && F(p, "y") != null)
                        r = tb.ImagineWalkTo(F(p, "x").Value, F(p, "y").Value, F(p, "speed") ?? PilotToolbox.DefaultSpeed, seconds);
                    else if (F(p, "vx") != null || F(p, "vy") != null || F(p, "wz") != null)
                        r = tb.ImagineMove(F(p, "vx") ?? 0f, F(p, "vy") ?? 0f, F(p, "wz") ?? 0f, seconds);
                    else
                        r = new PilotActionResult { accepted = false, outcome = "rejected", detail = "give x and y, or vx, vy, wz" };
                    FromResult(o, r);
                    yield break;
                }
                case "robot_stop":
                    FromResult(o, tb.Stop(S(p, "note")));
                    yield break;
                case "robot_walk_to":
                case "robot_move":
                case "robot_wait":
                {
                    PilotActionResult issued;
                    if (name == "robot_walk_to")
                    {
                        if (F(p, "x") == null || F(p, "y") == null)
                        {
                            o.Set("x and y are required", true);
                            yield break;
                        }
                        issued = tb.WalkTo(F(p, "x").Value, F(p, "y").Value, F(p, "speed") ?? PilotToolbox.DefaultSpeed, S(p, "note"));
                    }
                    else if (name == "robot_move")
                    {
                        issued = tb.Move(F(p, "vx") ?? 0f, F(p, "vy") ?? 0f, F(p, "wz") ?? 0f, F(p, "seconds") ?? 1f, S(p, "note"));
                    }
                    else
                        issued = new PilotActionResult { accepted = true };
                    if (!issued.accepted)
                    {
                        FromResult(o, issued);
                        yield break;
                    }
                    var maxWait = F(p, "max_wait_s") ?? (name == "robot_wait" ? 5f : 8f);
                    if (!(maxWait > 0f))
                    {
                        issued.observation = tb.Observe();
                        FromResult(o, issued);
                        yield break;
                    }
                    var w = tb.BeginWait(maxWait);
                    var wallStart = Time.realtimeSinceStartup;
                    var wallCap = Mathf.Min(maxWait * 2f + 2f, 70f);
                    while (!(name == "robot_wait" ? WaitSettled(w) : tb.Settled(w)) && Time.realtimeSinceStartup - wallStart < wallCap)
                        yield return null;
                    FromResult(o, tb.Conclude(w, issued));
                    yield break;
                }
                default:
                    o.Set($"unknown tool {name}", true);
                    yield break;
            }
        }

        // standing still is not an order: wait for attention or the time only (as the MCP robot_wait)
        bool WaitSettled(PilotWait w) => pilot.Attention != w.Attention || pilot.Controller.TotalTime - w.Start >= w.MaxWait;

        // --- the fixed prefix: system prompt and tools never change within a run, so they are cached ------------------

        public const string SystemPrompt =
            "You pilot a Unitree Go2 robot dog in the Break My Bot game. A human player builds obstacles and disturbs the robot (pushes, ice, " +
            "pits, balls, payloads). You act only through the tools; a trained locomotion policy executes your orders at 50 Hz.\n\n" +
            "Frames: the Isaac world frame, x and y in metres on the ground plane; yaw and bearings in degrees counter-clockwise (a positive " +
            "bearing is to the robot's LEFT). Velocities vx (forward), vy (left) in m/s and wz (turn left) in rad/s, robot frame, clamped to ±1.\n\n" +
            "Safety layers run beside you: a world model imagines every order and VETOES one that would probably fall (P(fall within 1 s) > 0.5), " +
            "a lookahead HALTS a running order before a hazard, and a guard slows the robot to a cautious gait after a surprise alarm. A " +
            "veto or halt is information: plan round the hazard, do not repeat the same order. The world model sees geometry, not friction: " +
            "it cannot foresee ice. Hidden traps are reported as set, never where.\n\n" +
            "How to work: an order call waits until something worth a decision happens (arrival, end of a move, halt, alarm, fall, a player " +
            "action, goal reached, time up) and returns the reason plus a fresh observation, so one call normally covers one leg of the " +
            "route; call robot_observe only at the start. Keep waypoints at least 0.6 m clear of obstacles and ice. Use robot_imagine when " +
            "a leg looks risky. The player watches your reasoning live: think briefly and concretely, and put a one-sentence reason in the " +
            "note of each order. Time is limited: prefer few, well-chosen orders.";

        public const string CameraPrompt =
            "\n\nWhat you see: there is no map. You see the world only through the robot's front camera (120° wide, mounted on its head about " +
            "0.4 m above the ground, looking straight ahead), and every robot_observe and every order result comes with the current picture. " +
            "Obstacles and ice are not listed: judge them from the picture. Steps, boxes and walls show as edges and faces, a pit as a missing " +
            "floor, ice as a smooth pale or glossy patch, but a ground the same colour as ice can fool you, and what is outside the picture " +
            "is unknown. To look elsewhere, turn the robot (robot_move with wz). The goal is given by its coordinates and bearing; steer by " +
            "them and use the picture to avoid what is in the way. If unsure, imagine the order first and go slowly.";

        static JObject Tool(string name, string description, JObject properties, params string[] required)
        {
            var schema = new JObject { ["type"] = "object", ["properties"] = properties };
            if (required.Length > 0)
                schema["required"] = new JArray(required);
            return new JObject { ["name"] = name, ["description"] = description, ["eager_input_streaming"] = true, ["input_schema"] = schema };
        }

        static JObject Num(string description) => new JObject { ["type"] = "number", ["description"] = description };
        static JObject Str(string description) => new JObject { ["type"] = "string", ["description"] = description };

        static readonly JArray Tools = BuildTools(false);
        static readonly JArray ToolsCamera = BuildTools(true);

        public static JArray BuildTools(bool camera)
        {
            var wait = Num("Simulated seconds to wait for an outcome; 0 = return at once (default 8, max 60)");
            var note = Str("One short sentence: why this order (shown to the player on the HUD)");
            return new JArray
            {
                Tool("robot_observe", camera
                    ? "Observe the robot: pose, base-frame velocity, goal distance and bearing, time left, the world model's P(fall within 0.2/0.5/1 s) and surprise score, the guard state, the current order and the player's actions since the last observation (without where), plus the picture from the robot's front camera. Obstacles and ice are not listed: look at the picture."
                    : "Observe the robot: pose, base-frame velocity, goal distance and bearing, time left, the world model's P(fall within 0.2/0.5/1 s) and surprise score, the guard state, the current order, visible obstacles and painted ice within 8 m, and the player's actions since the last observation.", new JObject()),
                Tool("robot_walk_to", "Walk to a point (x, y) in the world frame. Turns on the spot if the target is more than 60 degrees off, slows within 1 m, arrives within 0.3 m. Waits for an outcome (arrived, halted, vetoed, alarm, fall, player action) and returns it with a fresh observation.",
                    new JObject { ["x"] = Num("Target x (m)"), ["y"] = Num("Target y (m)"), ["speed"] = Num("Walking speed in m/s (0.1-1.0, default 0.6)"), ["note"] = note, ["max_wait_s"] = wait }, "x", "y"),
                Tool("robot_move", "Hold a velocity for some seconds, then stand. Same safety layers and waiting as robot_walk_to.",
                    new JObject { ["vx"] = Num("Forward velocity (m/s)"), ["vy"] = Num("Leftward velocity (m/s)"), ["wz"] = Num("Turn rate, positive = left (rad/s)"), ["seconds"] = Num("Duration (s, up to 10)"), ["note"] = note, ["max_wait_s"] = wait }, "vx", "vy", "wz", "seconds"),
                Tool("robot_stop", "Stop and stand still, cancelling the running order. Returns at once.", new JObject { ["note"] = note }),
                Tool("robot_wait", "Keep the current order (or standing) and wait for the next event worth a decision, at most max_wait_s simulated seconds.", new JObject { ["max_wait_s"] = Num("Simulated seconds to wait (default 5, max 60)") }),
                Tool("robot_imagine", "Imagine an order in the world model WITHOUT executing it. Give x, y (and speed) for a walk, or vx, vy, wz for a velocity command. Returns the imagined end pose, path and the highest predicted P(fall within 0.2/0.5/1 s).",
                    new JObject { ["x"] = Num("Target x (m)"), ["y"] = Num("Target y (m)"), ["speed"] = Num("Walking speed (m/s)"), ["vx"] = Num("Forward velocity (m/s)"), ["vy"] = Num("Leftward velocity (m/s)"), ["wz"] = Num("Turn rate (rad/s)"), ["seconds"] = Num("How far to imagine (s, up to 3; default 2)") }),
                Tool("challenge_start", "Start a Claude-vs-player round: a goal point (random 6-12 m away unless given) and a time limit.",
                    new JObject { ["goal_x"] = Num("Goal x (m)"), ["goal_y"] = Num("Goal y (m)"), ["seed"] = Num("Seed for a random goal"), ["time_limit_s"] = Num("Time limit (s, 10-600, default 90)"), ["turn_based"] = new JObject { ["type"] = "boolean", ["description"] = "Pause the simulation while no order runs" } }),
                Tool("challenge_status", "The current round (goal, time left, distance, score) and the last result.", new JObject()),
            };
        }
    }
}
