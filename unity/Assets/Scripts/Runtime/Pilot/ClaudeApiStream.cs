using System;
using System.Collections;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Text;
using Newtonsoft.Json.Linq;
using UnityEngine;
using UnityEngine.Networking;

namespace BMB
{
    /// <summary>Server-sent events: feed it text as it arrives, get complete (event, data) pairs back.</summary>
    public sealed class SseParser
    {
        readonly StringBuilder buffer = new StringBuilder();

        /// <summary>Appends a chunk and returns the events it completed (an event ends at a blank line).</summary>
        public List<(string name, string data)> Feed(string chunk)
        {
            var events = new List<(string, string)>();
            buffer.Append(chunk.Replace("\r\n", "\n"));
            while (true)
            {
                var s = buffer.ToString();
                var end = s.IndexOf("\n\n", StringComparison.Ordinal);
                if (end < 0)
                    break;
                var block = s.Substring(0, end);
                buffer.Remove(0, end + 2);
                string name = null;
                var data = new StringBuilder();
                foreach (var line in block.Split('\n'))
                {
                    if (line.StartsWith("event:", StringComparison.Ordinal))
                        name = line.Substring(6).Trim();
                    else if (line.StartsWith("data:", StringComparison.Ordinal))
                    {
                        if (data.Length > 0)
                            data.Append('\n');
                        data.Append(line.Substring(5).TrimStart());
                    }
                }
                if (data.Length > 0)
                    events.Add((name, data.ToString()));
            }
            return events;
        }
    }

    /// <summary>
    /// Builds one assistant message from the Messages API stream events (docs: message_start, content_block_start / _delta /
    /// _stop, message_delta, message_stop). The blocks are kept exactly as received (thinking blocks with their signature,
    /// unknown block types verbatim) because the next request must replay them byte for byte; tool inputs are parsed when
    /// their block stops, and a failure marks the call invalid instead of running it.
    /// </summary>
    public sealed class ClaudeStreamAccumulator
    {
        sealed class Partial
        {
            public JObject Block;
            public StringBuilder Json;       // tool_use input fragments
            public ThoughtEntry Entry;       // the HUD row of a thinking / text block
            public bool InvalidJson;
        }

        readonly Dictionary<int, Partial> open = new Dictionary<int, Partial>();
        readonly PilotThoughts thoughts;
        bool sawOutput;

        public readonly JArray Content = new JArray();
        public string StopReason { get; private set; }
        public string StopCategory { get; private set; }
        public string MessageId { get; private set; }
        public string ServedBy { get; private set; }
        public int InputTokens { get; private set; }
        public int CacheReadTokens { get; private set; }
        public int OutputTokens { get; private set; }
        public string Error { get; private set; }
        public bool Finished { get; private set; }
        public readonly HashSet<string> InvalidToolCalls = new HashSet<string>();

        public ClaudeStreamAccumulator(PilotThoughts thoughts = null) => this.thoughts = thoughts;

        public void OnEvent(JObject e)
        {
            switch ((string)e["type"])
            {
                case "message_start":
                    var msg = e["message"] as JObject;
                    MessageId = msg?["id"]?.Type == JTokenType.String ? (string)msg["id"] : null;
                    ServedBy = msg?["model"]?.Type == JTokenType.String ? (string)msg["model"] : null;
                    ReadUsage(msg?["usage"]);
                    break;
                case "content_block_start":
                    Start((int)e["index"], (JObject)e["content_block"].DeepClone());
                    break;
                case "content_block_delta":
                    Delta((int)e["index"], (JObject)e["delta"]);
                    break;
                case "content_block_stop":
                    Stop((int)e["index"]);
                    break;
                case "message_delta":
                    // the API sends "stop_details": null (a JSON null is a JValue, not C# null): look only into real objects
                    StopReason = (e["delta"] as JObject)?["stop_reason"]?.Type == JTokenType.String ? (string)e["delta"]["stop_reason"] : StopReason;
                    StopCategory = ((e["delta"] as JObject)?["stop_details"] as JObject)?["category"]?.Type == JTokenType.String
                        ? (string)e["delta"]["stop_details"]["category"] : StopCategory;
                    ReadUsage(e["usage"]);
                    break;
                case "message_stop":
                    Finished = true;
                    break;
                case "error":
                    var err = e["error"] as JObject;
                    Error = $"{(string)err?["type"]}: {(string)err?["message"]}";
                    Finished = true;
                    break;
            }
        }

        void ReadUsage(JToken u)
        {
            if (!(u is JObject))
                return;
            InputTokens = (int?)u["input_tokens"] ?? InputTokens;
            CacheReadTokens = (int?)u["cache_read_input_tokens"] ?? CacheReadTokens;
            OutputTokens = (int?)u["output_tokens"] ?? OutputTokens;
        }

        void FirstOutput()
        {
            if (sawOutput)
                return;
            sawOutput = true;
            thoughts?.FirstToken();
        }

        void Start(int index, JObject block)
        {
            FirstOutput();
            var p = new Partial { Block = block };
            switch ((string)block["type"])
            {
                case "thinking":
                    block["thinking"] ??= "";
                    block["signature"] ??= "";
                    p.Entry = thoughts?.Begin(ThoughtKind.Think);
                    break;
                case "text":
                    block["text"] ??= "";
                    p.Entry = thoughts?.Begin(ThoughtKind.Say);
                    break;
                case "tool_use":
                    p.Json = new StringBuilder();
                    break;
            }
            open[index] = p;
            Content.Add(block);
        }

        void Delta(int index, JObject d)
        {
            if (!open.TryGetValue(index, out var p))
                return;
            switch ((string)d["type"])
            {
                case "text_delta":
                    Append(p, "text", (string)d["text"]);
                    break;
                case "thinking_delta":
                    Append(p, "thinking", (string)d["thinking"]);
                    break;
                case "signature_delta":
                    p.Block["signature"] = (string)p.Block["signature"] + (string)d["signature"];
                    break;
                case "input_json_delta":
                    p.Json?.Append((string)d["partial_json"]);
                    break;
            }
        }

        void Append(Partial p, string field, string delta)
        {
            if (string.IsNullOrEmpty(delta))
                return;
            p.Block[field] = (string)p.Block[field] + delta;
            if (p.Entry != null)
                thoughts.Append(p.Entry, delta);
        }

        void Stop(int index)
        {
            if (!open.TryGetValue(index, out var p))
                return;
            thoughts?.End(p.Entry);
            if (p.Json != null)
            {
                var raw = p.Json.ToString();
                try
                {
                    p.Block["input"] = string.IsNullOrWhiteSpace(raw) ? new JObject() : JToken.Parse(raw);
                    if (!(p.Block["input"] is JObject))
                        throw new FormatException("tool input is not an object");
                }
                catch (Exception)
                {
                    // eager input streaming does not validate: a truncated or invalid input is reported, never executed
                    p.Block["input"] = new JObject();
                    InvalidToolCalls.Add((string)p.Block["id"]);
                }
            }
            open.Remove(index);
        }

        /// <summary>The tool_use blocks of the message, in order.</summary>
        public List<JObject> ToolUses()
        {
            var list = new List<JObject>();
            foreach (JObject b in Content)
                if ((string)b["type"] == "tool_use")
                    list.Add(b);
            return list;
        }
    }

    /// <summary>How a request reaches the model: a coroutine that raises each stream event on the main thread.</summary>
    public interface IClaudeTransport
    {
        /// <summary>Sends <paramref name="body"/>; <paramref name="onEvent"/> gets every stream event; <paramref name="onFailed"/> (status, message) a failed request.</summary>
        IEnumerator Send(JObject body, Action<JObject> onEvent, Action<long, string> onFailed);
    }

    /// <summary>
    /// The Messages API over HTTPS with <see cref="UnityWebRequest"/> (raw HTTP: the official C# SDK targets runtimes Unity's
    /// Mono does not ship). Events are parsed as the bytes arrive and queued for the main thread.
    /// </summary>
    public sealed class UnityWebRequestTransport : IClaudeTransport
    {
        public const string ApiVersion = "2026-10-21";
        public const string FallbackBeta = "server-side-fallback-2026-07-01";

        readonly string url, apiKey;
        readonly bool fallbacks;

        public UnityWebRequestTransport(string baseUrl, string apiKey, bool fallbacks)
        {
            url = baseUrl.TrimEnd('/') + "/v1/messages";
            this.apiKey = apiKey;
            this.fallbacks = fallbacks;
        }

        sealed class Handler : DownloadHandlerScript
        {
            readonly Decoder decoder = Encoding.UTF8.GetDecoder();
            readonly SseParser parser = new SseParser();
            public readonly ConcurrentQueue<JObject> Events = new ConcurrentQueue<JObject>();
            public readonly StringBuilder Raw = new StringBuilder();   // for an error body (not SSE)

            public Handler() : base(new byte[8192]) { }

            protected override bool ReceiveData(byte[] data, int length)
            {
                if (data == null || length == 0)
                    return true;
                var chars = new char[Encoding.UTF8.GetMaxCharCount(length)];
                var n = decoder.GetChars(data, 0, length, chars, 0);
                var text = new string(chars, 0, n);
                if (Raw.Length < 16384)
                    Raw.Append(text);
                foreach (var (_, json) in parser.Feed(text))
                {
                    try { Events.Enqueue(JObject.Parse(json)); }
                    catch (Exception) { /* a partial or foreign line: skip */ }
                }
                return true;
            }
        }

        public IEnumerator Send(JObject body, Action<JObject> onEvent, Action<long, string> onFailed)
        {
            var handler = new Handler();
            using var req = new UnityWebRequest(url, "POST")
            {
                uploadHandler = new UploadHandlerRaw(Encoding.UTF8.GetBytes(body.ToString(Newtonsoft.Json.Formatting.None))),
                downloadHandler = handler,
            };
            req.SetRequestHeader("Content-Type", "application/json");
            req.SetRequestHeader("x-api-key", apiKey);
            req.SetRequestHeader("anthropic-version", ApiVersion);
            req.SetRequestHeader("accept", "text/event-stream");
            if (fallbacks)
                req.SetRequestHeader("anthropic-beta", FallbackBeta);
            req.SendWebRequest();
            while (!req.isDone || !handler.Events.IsEmpty)
            {
                while (handler.Events.TryDequeue(out var e))
                {
                    try
                    {
                        onEvent(e);
                    }
                    catch (Exception ex)
                    {
                        // a bug in handling an event must end the request with a message, not leave the run hanging
                        req.Abort();
                        onFailed(-1, $"could not handle a stream event ({ex.GetType().Name}: {ex.Message})");
                        yield break;
                    }
                }
                yield return null;
            }
            if (req.result != UnityWebRequest.Result.Success)
            {
                var message = req.error;
                var raw = handler.Raw.ToString();
                if (raw.StartsWith("{", StringComparison.Ordinal))
                {
                    try { message = $"{(string)JObject.Parse(raw)["error"]?["type"]}: {(string)JObject.Parse(raw)["error"]?["message"]}"; }
                    catch (Exception) { message = raw; }
                }
                onFailed(req.responseCode, message);
            }
        }
    }
}
