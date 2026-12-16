using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using BMB.Editor;
using Newtonsoft.Json.Linq;
using NUnit.Framework;
using UnityEngine;

namespace BMB.Tests
{
    /// <summary>
    /// The in-game Claude API agent (route B) without a network: the SSE parser, the stream accumulator (thinking blocks with
    /// their signatures, tool inputs from fragments, invalid JSON), and the whole loop against a scripted transport: what it
    /// puts in the request (fixed system prompt and tools, cached, summarized thinking), how it replays the assistant turn and
    /// answers every tool call, and what the HUD feed shows.
    /// </summary>
    public class ClaudeApiAgentTests
    {
        HeadlessWorld world;

        [TearDown]
        public void TearDown() => world?.Dispose();

        // --- SSE ------------------------------------------------------------------------------------------------

        [Test]
        public void Sse_parser_handles_chunks_crlf_and_multiline_data()
        {
            var p = new SseParser();
            Assert.AreEqual(0, p.Feed("event: message_start\r\ndata: {\"type\":\"mess").Count);
            var e = p.Feed("age_start\"}\r\n\r\nevent: ping\ndata: {\"type\":\"ping\"}\n\n: comment\n\n");
            Assert.AreEqual(2, e.Count);
            Assert.AreEqual(("message_start", "{\"type\":\"message_start\"}"), e[0]);
            Assert.AreEqual("ping", e[1].name);
            var multi = p.Feed("data: a\ndata: b\n\n");
            Assert.AreEqual("a\nb", multi[0].data);
        }

        // --- scripted streams -----------------------------------------------------------------------------------

        static JObject Ev(string json) => JObject.Parse(json);

        static IEnumerable<JObject> ThinkingTextAndTool(string toolName, string[] jsonFragments, string stopReason = "tool_use")
        {
            yield return Ev("{\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\",\"usage\":{\"input_tokens\":100,\"cache_read_input_tokens\":40}}}");
            yield return Ev("{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}");
            yield return Ev("{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Goal is 6 m ahead, \"}}");
            yield return Ev("{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"nothing in the way.\"}}");
            yield return Ev("{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"SIG-\"}}");
            yield return Ev("{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"ABC\"}}");
            yield return Ev("{\"type\":\"content_block_stop\",\"index\":0}");
            yield return Ev("{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
            yield return Ev("{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Heading out.\"}}");
            yield return Ev("{\"type\":\"content_block_stop\",\"index\":1}");
            yield return Ev($"{{\"type\":\"content_block_start\",\"index\":2,\"content_block\":{{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"{toolName}\",\"input\":{{}}}}}}");
            foreach (var f in jsonFragments)
                yield return new JObject { ["type"] = "content_block_delta", ["index"] = 2, ["delta"] = new JObject { ["type"] = "input_json_delta", ["partial_json"] = f } };
            yield return Ev("{\"type\":\"content_block_stop\",\"index\":2}");
            yield return Ev($"{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{stopReason}\"}},\"usage\":{{\"output_tokens\":55}}}}");
            yield return Ev("{\"type\":\"message_stop\"}");
        }

        static IEnumerable<JObject> TextOnly(string text)
        {
            yield return Ev("{\"type\":\"message_start\",\"message\":{\"id\":\"msg_2\",\"usage\":{\"input_tokens\":10}}}");
            yield return Ev("{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
            yield return new JObject { ["type"] = "content_block_delta", ["index"] = 0, ["delta"] = new JObject { ["type"] = "text_delta", ["text"] = text } };
            yield return Ev("{\"type\":\"content_block_stop\",\"index\":0}");
            yield return Ev("{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}");
            yield return Ev("{\"type\":\"message_stop\"}");
        }

        sealed class ScriptedTransport : IClaudeTransport
        {
            public readonly Queue<Func<(long status, string error, IEnumerable<JObject> events)>> Script = new Queue<Func<(long, string, IEnumerable<JObject>)>>();
            public readonly List<JObject> Requests = new List<JObject>();

            public ScriptedTransport Reply(IEnumerable<JObject> events)
            {
                var list = events.ToList();
                Script.Enqueue(() => (0, null, list));
                return this;
            }

            public ScriptedTransport Fail(long status, string message)
            {
                Script.Enqueue(() => (status, message, Enumerable.Empty<JObject>()));
                return this;
            }

            public IEnumerator Send(JObject body, Action<JObject> onEvent, Action<long, string> onFailed)
            {
                Requests.Add((JObject)body.DeepClone());   // the history grows after the call: keep what was sent
                var (status, error, events) = Script.Dequeue()();
                if (error != null)
                {
                    onFailed(status, error);
                    yield break;
                }
                foreach (var e in events)
                {
                    onEvent(e);
                    yield return null;   // events arrive over several frames
                }
            }
        }

        // --- accumulator ----------------------------------------------------------------------------------------

        [Test]
        public void Accumulator_keeps_thinking_with_its_signature_and_assembles_tool_input_from_fragments()
        {
            var thoughts = new PilotThoughts();
            var acc = new ClaudeStreamAccumulator(thoughts);
            foreach (var e in ThinkingTextAndTool("robot_walk_to", new[] { "{\"x\": 3", ".5, \"y\":", " 1}" }))
                acc.OnEvent(e);
            Assert.IsTrue(acc.Finished);
            Assert.AreEqual("tool_use", acc.StopReason);
            Assert.AreEqual(100, acc.InputTokens);
            Assert.AreEqual(40, acc.CacheReadTokens);
            Assert.AreEqual(55, acc.OutputTokens);
            var thinking = (JObject)acc.Content[0];
            Assert.AreEqual("Goal is 6 m ahead, nothing in the way.", (string)thinking["thinking"]);
            Assert.AreEqual("SIG-ABC", (string)thinking["signature"]);
            Assert.AreEqual("Heading out.", (string)acc.Content[1]["text"]);
            var use = acc.ToolUses().Single();
            Assert.AreEqual(3.5f, (float)use["input"]["x"], 1e-6);
            Assert.AreEqual(1f, (float)use["input"]["y"], 1e-6);
            Assert.IsEmpty(acc.InvalidToolCalls);
            // the HUD feed: the streamed thinking and text became entries, closed at their block's end
            Assert.AreEqual(ThoughtKind.Think, thoughts.Entries[0].Kind);
            Assert.AreEqual("Goal is 6 m ahead, nothing in the way.", thoughts.Entries[0].Text);
            Assert.IsFalse(thoughts.Entries[0].Streaming);
            Assert.AreEqual(ThoughtKind.Say, thoughts.Entries[1].Kind);
        }

        [Test]
        public void Accumulator_flags_a_cut_off_tool_input_and_never_hands_it_out_as_valid()
        {
            var acc = new ClaudeStreamAccumulator();
            foreach (var e in ThinkingTextAndTool("robot_walk_to", new[] { "{\"x\": 3.5, \"y\": " }, "max_tokens"))
                acc.OnEvent(e);
            Assert.Contains("toolu_1", acc.InvalidToolCalls.ToList());
        }

        [Test]
        public void Accumulator_replays_unknown_blocks_verbatim_and_reports_stream_errors()
        {
            var acc = new ClaudeStreamAccumulator();
            acc.OnEvent(Ev("{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"fallback\",\"from\":{\"model\":\"a\"},\"to\":{\"model\":\"b\"}}}"));
            acc.OnEvent(Ev("{\"type\":\"content_block_stop\",\"index\":0}"));
            Assert.AreEqual("fallback", (string)acc.Content[0]["type"]);
            Assert.AreEqual("b", (string)acc.Content[0]["to"]["model"]);
            acc.OnEvent(Ev("{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}"));
            Assert.AreEqual("overloaded_error: Overloaded", acc.Error);
        }

        // --- the loop -------------------------------------------------------------------------------------------

        sealed class StubEyes : IPilotEyes
        {
            public int Shots;
            public readonly byte[] Jpeg;

            public StubEyes()
            {
                var tex = new Texture2D(8, 8, TextureFormat.RGB24, false);
                for (var y = 0; y < 8; y++)
                    for (var x = 0; x < 8; x++)
                        tex.SetPixel(x, y, new Color(x / 8f, y / 8f, 0.5f));
                tex.Apply();
                Jpeg = tex.EncodeToJPG(90);
                UnityEngine.Object.DestroyImmediate(tex);
            }

            public byte[] CaptureJpeg()
            {
                Shots++;
                return Jpeg;
            }

            public void Dispose() { }
        }

        ClaudeApiAgent MakeAgent(ScriptedTransport transport, out ClaudePilot pilot,
                                 ClaudeApiAgent.VisionMode vision = ClaudeApiAgent.VisionMode.Map, IPilotEyes eyes = null)
        {
            world = HeadlessWorld.Create();
            var robot = world.AddRobot("v2", Vector3.zero, worldModel: true);
            var manager = world.AddDisturbances(robot);
            var go = world.Add(new GameObject("Pilot"));
            pilot = go.AddComponent<ClaudePilot>();
            pilot.Configure(robot, manager);
            var challenge = go.AddComponent<PilotChallenge>();
            challenge.Configure(pilot);
            challenge.WriteResults = false;
            world.Run(1f);
            var agent = go.AddComponent<ClaudeApiAgent>();
            agent.TransportOverride = transport;
            agent.Vision = vision;
            agent.EyesOverride = eyes;
            return agent;
        }

        /// <summary>Drives a coroutine like Unity does (nested enumerators, one step of the world per frame).</summary>
        void Drive(IEnumerator root, int maxFrames = 4000)
        {
            var stack = new Stack<IEnumerator>();
            stack.Push(root);
            for (var frame = 0; frame < maxFrames && stack.Count > 0; frame++)
            {
                while (stack.Count > 0)
                {
                    var top = stack.Peek();
                    if (!top.MoveNext())
                    {
                        stack.Pop();
                        continue;
                    }
                    if (top.Current is IEnumerator inner)
                    {
                        stack.Push(inner);
                        continue;
                    }
                    break;   // yielded null / a wait: next frame
                }
                world.Step();
            }
            Assert.AreEqual(0, stack.Count, "the loop did not finish");
        }

        [Test]
        public void The_loop_sends_a_stable_cached_request_replays_the_assistant_turn_and_answers_every_tool_call()
        {
            var t = new ScriptedTransport()
                .Reply(ThinkingTextAndTool("robot_observe", new[] { "{}" }))
                .Reply(ThinkingTextAndTool("robot_walk_to", new[] { "{\"x\": 1.5, ", "\"y\": 0, \"max_wait_s\": 0, \"note\": \"short hop\"}" }))
                .Reply(TextOnly("Done."));
            var agent = MakeAgent(t, out var pilot);
            PilotThoughts.Instance.Clear();

            Drive(agent.BeginByHand("go"));

            Assert.AreEqual(3, t.Requests.Count);
            Assert.IsFalse(agent.Running);
            var r1 = t.Requests[0];
            var r2 = t.Requests[1];
            var r3 = t.Requests[2];
            Assert.AreEqual("claude-opus-5-5", (string)r1["model"]);
            Assert.IsTrue((bool)r1["stream"]);
            Assert.AreEqual("ephemeral", (string)r1["cache_control"]["type"]);
            Assert.AreEqual("adaptive", (string)r1["thinking"]["type"]);
            Assert.AreEqual("summarized", (string)r1["thinking"]["display"]);
            Assert.AreEqual("medium", (string)r1["output_config"]["effort"]);
            Assert.IsNull(r1["tool_choice"], "forced tool use is rejected by this model");
            Assert.IsNull(r1["temperature"]);
            foreach (JObject tool in r1["tools"])
                Assert.IsTrue((bool)tool["eager_input_streaming"], (string)tool["name"]);

            // the cached prefix does not move between turns
            Assert.AreEqual((string)r1["system"], (string)r2["system"]);
            Assert.IsTrue(JToken.DeepEquals(r1["tools"], r2["tools"]));
            Assert.IsTrue(JToken.DeepEquals(r1["tools"], r3["tools"]));

            // turn 2: user, assistant (thinking replayed byte for byte, text, tool_use), user (tool_result)
            var m2 = (JArray)r2["messages"];
            Assert.AreEqual(3, m2.Count);
            Assert.AreEqual("assistant", (string)m2[1]["role"]);
            var blocks = (JArray)m2[1]["content"];
            Assert.AreEqual("thinking", (string)blocks[0]["type"]);
            Assert.AreEqual("Goal is 6 m ahead, nothing in the way.", (string)blocks[0]["thinking"]);
            Assert.AreEqual("SIG-ABC", (string)blocks[0]["signature"]);
            Assert.AreEqual("tool_use", (string)blocks[2]["type"]);
            var res = (JArray)m2[2]["content"];
            Assert.AreEqual("tool_result", (string)res[0]["type"]);
            Assert.AreEqual("toolu_1", (string)res[0]["tool_use_id"]);
            StringAssert.Contains("\"x\"", (string)res[0]["content"], "robot_observe returns the observation");

            // history is append-only: turn 3 starts with exactly turn 2's messages
            var m3 = (JArray)r3["messages"];
            Assert.AreEqual(5, m3.Count);
            for (var i = 0; i < m2.Count; i++)
                Assert.IsTrue(JToken.DeepEquals(m2[i], m3[i]), $"message {i} changed");

            // the order reached the pilot, with its note on the HUD feed, and the streamed thinking is there too
            Assert.AreEqual(1, pilot.OrdersIssued);
            var feed = PilotThoughts.Instance.Entries;
            Assert.IsTrue(feed.Any(e => e.Kind == ThoughtKind.Think && e.Text.Contains("nothing in the way")));
            Assert.IsTrue(feed.Any(e => e.Kind == ThoughtKind.Call && e.Text.Contains("walk")), string.Join(" | ", feed.Select(e => e.Kind + ":" + e.Text)));
            Assert.IsTrue(feed.Any(e => e.Kind == ThoughtKind.Say && e.Text == "Done."));
            Assert.GreaterOrEqual(PilotThoughts.Instance.Turns, 3);
            Assert.GreaterOrEqual(PilotThoughts.Instance.LastFirstTokenSeconds, 0f);
            Assert.AreEqual(State(PilotThoughts.Instance), LiveState.Idle);
        }

        static LiveState State(PilotThoughts t) => t.State;

        [Test]
        public void A_cut_off_input_and_an_unknown_tool_come_back_as_errors_not_orders()
        {
            var t = new ScriptedTransport()
                .Reply(ThinkingTextAndTool("robot_walk_to", new[] { "{\"x\": 2, \"y\": " }, "tool_use"))
                .Reply(ThinkingTextAndTool("robot_fly", new[] { "{}" }))
                .Reply(TextOnly("ok"));
            var agent = MakeAgent(t, out var pilot);

            Drive(agent.BeginByHand("go"));

            Assert.AreEqual(0, pilot.OrdersIssued);
            var r2 = (JArray)t.Requests[1]["messages"];
            var first = (JObject)((JArray)r2[2]["content"])[0];
            Assert.IsTrue((bool)first["is_error"]);
            StringAssert.Contains("INVALID_JSON", (string)first["content"]);
            var r3 = (JArray)t.Requests[2]["messages"];
            var second = (JObject)((JArray)r3[4]["content"])[0];
            Assert.IsTrue((bool)second["is_error"]);
            StringAssert.Contains("unknown tool", (string)second["content"]);
        }

        [Test]
        public void A_transient_failure_is_retried_and_a_refusal_ends_the_run_cleanly()
        {
            var t = new ScriptedTransport()
                .Fail(529, "overloaded_error: Overloaded")
                .Reply(TextOnly("fine"));
            var agent = MakeAgent(t, out _);
            Drive(agent.BeginByHand("go"));
            Assert.AreEqual(2, t.Requests.Count, "one retry");
            Assert.AreEqual(1, agent.Calls);

            world.Dispose();
            var refusal = new ScriptedTransport().Reply(new[]
            {
                Ev("{\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"usage\":{\"input_tokens\":1}}}"),
                Ev("{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\",\"stop_details\":{\"type\":\"refusal\",\"category\":\"cyber\"}},\"usage\":{\"output_tokens\":0}}"),
                Ev("{\"type\":\"message_stop\"}"),
            });
            var agent2 = MakeAgent(refusal, out _);
            Drive(agent2.BeginByHand("go"));
            Assert.IsFalse(agent2.Running);
            Assert.IsTrue(PilotThoughts.Instance.Entries.Any(e => e.Kind == ThoughtKind.Error && e.Text.Contains("declined")));
        }

        [Test]
        public void Without_a_key_the_run_does_not_start_and_says_why()
        {
            var t = new ScriptedTransport();
            var agent = MakeAgent(t, out _);
            agent.TransportOverride = null;
            var saved = Environment.GetEnvironmentVariable("ANTHROPIC_API_KEY");
            Environment.SetEnvironmentVariable("ANTHROPIC_API_KEY", null);
            try
            {
                if (ClaudeApiAgent.ResolveKey() != null)
                    Assert.Ignore("a key file exists on this machine");
                Assert.IsFalse(agent.StartRun("go"));
                StringAssert.Contains("ANTHROPIC_API_KEY", agent.LastError);
            }
            finally
            {
                Environment.SetEnvironmentVariable("ANTHROPIC_API_KEY", saved);
            }
        }

        // --- camera mode -----------------------------------------------------------------------------------------

        [Test]
        public void In_camera_mode_every_observation_and_order_result_carries_the_picture_and_the_prompt_says_there_is_no_map()
        {
            var eyes = new StubEyes();
            var t = new ScriptedTransport()
                .Reply(ThinkingTextAndTool("robot_observe", new[] { "{}" }))
                .Reply(ThinkingTextAndTool("robot_walk_to", new[] { "{\"x\": 1.5, \"y\": 0, \"max_wait_s\": 0}" }))
                .Reply(ThinkingTextAndTool("robot_imagine", new[] { "{\"x\": 2, \"y\": 0}" }))
                .Reply(TextOnly("Done."));
            var agent = MakeAgent(t, out var pilot, ClaudeApiAgent.VisionMode.Camera, eyes);
            PilotThoughts.Instance.Clear();

            Drive(agent.BeginByHand("go"));

            StringAssert.Contains("there is no map", (string)t.Requests[0]["system"]);
            var observe = ((JArray)t.Requests[0]["tools"]).First(x => (string)x["name"] == "robot_observe");
            StringAssert.Contains("front camera", (string)observe["description"]);
            Assert.IsTrue(JToken.DeepEquals(t.Requests[0]["tools"], t.Requests[3]["tools"]), "tools stay fixed within a run");

            // turn 2 carries the observe result: a text block (the observation) and an image block (the JPEG)
            var observeResult = (JObject)((JArray)((JArray)t.Requests[1]["messages"])[2]["content"])[0];
            var blocks = (JArray)observeResult["content"];
            Assert.AreEqual("text", (string)blocks[0]["type"]);
            Assert.AreEqual("image", (string)blocks[1]["type"]);
            Assert.AreEqual("base64", (string)blocks[1]["source"]["type"]);
            Assert.AreEqual("image/jpeg", (string)blocks[1]["source"]["media_type"]);
            CollectionAssert.AreEqual(eyes.Jpeg, Convert.FromBase64String((string)blocks[1]["source"]["data"]));
            var observation = JObject.Parse((string)blocks[0]["text"]);
            Assert.AreEqual(0, ((JArray)observation["obstacles"]).Count, "no obstacle list in camera mode");
            Assert.AreEqual(0, ((JArray)observation["ice"]).Count, "no ice list in camera mode");

            // an order result has the picture too; imagine and challenge answers do not
            var orderResult = (JObject)((JArray)((JArray)t.Requests[2]["messages"])[4]["content"])[0];
            Assert.IsInstanceOf<JArray>(orderResult["content"]);
            var imagineResult = (JObject)((JArray)((JArray)t.Requests[3]["messages"])[6]["content"])[0];
            Assert.AreEqual(JTokenType.String, imagineResult["content"].Type);
            Assert.AreEqual(2, eyes.Shots);

            // the HUD shows what the model was shown, and the pilot is back to the normal observation afterwards
            Assert.NotNull(PilotThoughts.Instance.View);
            Assert.Greater(PilotThoughts.Instance.ViewVersion, 0);
            Assert.IsFalse(pilot.CameraOnly);
        }

        [Test]
        public void Camera_only_pilot_gets_no_map_and_no_positions_of_what_the_player_changed()
        {
            world = HeadlessWorld.Create(flatGround: false);
            var level = world.AddLevelGround(new Vector2(20f, 20f));
            var robot = world.AddRobot("v2", Vector3.zero, worldModel: true);
            var manager = world.AddDisturbances(robot, level: level);
            var go = world.Add(new GameObject("Pilot"));
            var pilot = go.AddComponent<ClaudePilot>();
            pilot.Configure(robot, manager);
            world.Run(0.5f);
            pilot.Engage();
            manager.PlaceObstacle(new GroundFeature { type = GroundFeatureType.Box, size = new Vector2(1f, 1f), height = 0.1f }, new Vector3(-1f, 0f, 3f));
            manager.PaintFriction(new Vector3(1f, 0f, -3f), 1f, 0.1f);

            var mapObs = pilot.Toolbox.Observe(false);
            Assert.IsNotEmpty(mapObs.obstacles, "the map observation lists them");
            Assert.IsNotEmpty(mapObs.ice);

            pilot.CameraOnly = true;
            manager.PlaceObstacle(new GroundFeature { type = GroundFeatureType.Box, size = new Vector2(1f, 1f), height = 0.1f }, new Vector3(-2f, 0f, 5f));
            manager.PaintFriction(new Vector3(2f, 0f, -4f), 1f, 0.05f);
            world.Run(0.1f);
            var obs = pilot.Toolbox.Observe();
            Assert.IsEmpty(obs.obstacles);
            Assert.IsEmpty(obs.ice);
            var changes = obs.events.Where(e => (e.type == "obstacle" || e.type == "friction") && e.detail.Contains("look at the camera")).ToArray();
            Assert.AreEqual(2, changes.Length, "the two changes made in camera mode are reported without where or how much");
            foreach (var e in changes)
            {
                StringAssert.DoesNotContain("0.05", e.detail);
                StringAssert.DoesNotContain("(", e.detail, "no positions");
            }
            // what the robot feels is still reported
            manager.Push(new Vector2(0.5f, 0f));
            Assert.IsTrue(pilot.Toolbox.Observe().events.Any(e => e.type == "push" && e.detail.Contains("dv=")));
        }

        [Test]
        public void The_pilots_camera_renders_the_requested_size_as_an_upright_jpeg()
        {
            var itf = RobotInterface.Load();
            var robot = new GameObject("robot") { hideFlags = HideFlags.HideAndDontSave };
            try
            {
                var baseGo = new GameObject("base");
                baseGo.transform.SetParent(robot.transform, false);
                baseGo.transform.position = new Vector3(0f, 0.4f, 0f);
                var mount = new GameObject(RgbCamera.MountName);
                mount.transform.SetParent(baseGo.transform, false);
                var cam = RgbCamera.Attach(robot.transform, itf, RgbCameraEyes.Width, RgbCameraEyes.Height);
                var jpeg = cam.CaptureJpeg(80);
                Assert.Greater(jpeg.Length, 500);
                Assert.AreEqual(0xFF, jpeg[0]);
                Assert.AreEqual(0xD8, jpeg[1], "JPEG start marker");
                var tex = new Texture2D(2, 2);
                Assert.IsTrue(tex.LoadImage(jpeg));
                Assert.AreEqual(640, tex.width);
                Assert.AreEqual(360, tex.height);
                UnityEngine.Object.DestroyImmediate(tex);
                Assert.AreEqual(320, RgbCamera.Attach(robot.transform, itf).Width, "the default stays the model's 320 × 180");
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(robot);
            }
        }

        // A stream captured from the real API (claude-haiku-5-5, 2026-12-13), verbatim. It carries the fields the scripted streams
        // above leave out ("stop_details": null, "caller" on a tool_use, a ping, an empty first input fragment, padded data lines)
        // and that once threw "Cannot access child value on JValue" and left a run hanging.
        const string RealStream =
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-haiku-5-5\",\"id\":\"msg_011ChyhX2v7EuiTwyJxZZUvm\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"container\":null,\"stop_reason\":null,\"stop_sequence\":null,\"stop_details\":null,\"usage\":{\"input_tokens\":4,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":2520,\"cache_creation\":{\"ephemeral_5m_input_tokens\":0,\"ephemeral_1h_input_tokens\":0},\"output_tokens\":24,\"service_tier\":\"standard\",\"inference_geo\":\"global\",\"speed\":\"standard\"},\"diagnostics\":null}             }\n\n" +
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_01P73XFAVgHCq6MaPLwt2UL2\",\"name\":\"robot_observe\",\"input\":{},\"caller\":{\"type\":\"direct\"}}           }\n\n" +
            "event: ping\ndata: {\"type\": \"ping\"}\n\n" +
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\"}            }\n\n" +
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0        }\n\n" +
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\",\"stop_sequence\":null,\"stop_details\":null,\"container\":null},\"usage\":{\"input_tokens\":4,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":2520,\"output_tokens\":28,\"output_tokens_details\":{\"thinking_tokens\":0}}       }\n\n" +
            "event: message_stop\ndata: {\"type\":\"message_stop\" }\n\n";

        [Test]
        public void A_stream_captured_from_the_real_api_is_parsed_with_its_null_fields()
        {
            var acc = new ClaudeStreamAccumulator();
            var sse = new SseParser();
            foreach (var (_, data) in sse.Feed(RealStream))
                acc.OnEvent(JObject.Parse(data));
            Assert.IsNull(acc.Error);
            Assert.IsTrue(acc.Finished);
            Assert.AreEqual("tool_use", acc.StopReason);
            Assert.IsNull(acc.StopCategory);
            Assert.AreEqual(4, acc.InputTokens);
            Assert.AreEqual(2520, acc.CacheReadTokens);
            Assert.AreEqual(28, acc.OutputTokens);
            var use = acc.ToolUses().Single();
            Assert.AreEqual("robot_observe", (string)use["name"]);
            Assert.AreEqual(0, ((JObject)use["input"]).Count);
            Assert.IsEmpty(acc.InvalidToolCalls);
            Assert.AreEqual("direct", (string)use["caller"]["type"], "fields the API adds are kept for the replay");
        }

        [Test]
        public void The_loop_runs_on_a_stream_captured_from_the_real_api()
        {
            JObject[] Events() => new SseParser().Feed(RealStream).Select(e => JObject.Parse(e.data)).ToArray();
            var t = new ScriptedTransport().Reply(Events()).Reply(TextOnly("done"));
            var agent = MakeAgent(t, out var pilot);
            Drive(agent.BeginByHand("go"));
            Assert.AreEqual(2, t.Requests.Count, "the tool call was answered and the run went on");
            var second = (JArray)t.Requests[1]["messages"];
            Assert.AreEqual("toolu_01P73XFAVgHCq6MaPLwt2UL2", (string)second[2]["content"][0]["tool_use_id"]);
            Assert.AreEqual("direct", (string)second[1]["content"][0]["caller"]["type"], "the assistant turn is replayed as received");
        }
    }
}
