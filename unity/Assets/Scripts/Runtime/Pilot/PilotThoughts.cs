using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text;
using UnityEngine;

namespace BMB
{
    public enum ThoughtKind
    {
        /// <summary>The model's reasoning (streamed thinking summary, or the one-sentence note of an MCP order).</summary>
        Think,
        /// <summary>Plain text the model says between tool calls.</summary>
        Say,
        /// <summary>A tool call or order.</summary>
        Call,
        /// <summary>What a tool returned.</summary>
        Result,
        /// <summary>Something the pilot was told: a player action, an alarm, a fall.</summary>
        Event,
        Error,
    }

    public enum LiveState
    {
        Idle,
        /// <summary>Waiting for the model: since the last result went back (MCP) or the request was sent (API), no output yet.</summary>
        Thinking,
        /// <summary>The model's reply is arriving.</summary>
        Streaming,
        /// <summary>A tool is running (an order executing, or a wait).</summary>
        Acting,
    }

    public sealed class ThoughtEntry
    {
        public int Id;
        public ThoughtKind Kind;
        public double At;
        public bool Streaming;
        readonly StringBuilder text = new StringBuilder();
        string cached = "";
        bool dirty;

        public string Text
        {
            get
            {
                if (dirty)
                {
                    cached = text.ToString();
                    dirty = false;
                }
                return cached;
            }
        }

        public void Append(string s)
        {
            text.Append(s);
            dirty = true;
        }

        public void Set(string s)
        {
            text.Clear().Append(s);
            dirty = true;
        }
    }

    /// <summary>
    /// What the AI pilot is thinking and doing, live, for the HUD (docs/unity_handoff.md §13-ish: "CLAUDE · LIVE" card), and
    /// where the time goes. Fed by both routes: the MCP tools (Claude Code; its reasoning is only what it passes in an order's
    /// <c>note</c>) and the in-game API agent (<see cref="ClaudeApiAgent"/>; reasoning streamed token by token). Main thread only.
    ///
    /// Latency, measured per turn:
    /// <list type="bullet">
    /// <item><b>model</b>: from the moment a result went back to the model until its next call arrived (MCP: Claude Code's whole turn)
    /// or until the stream finished (API).</item>
    /// <item><b>first token</b> (API only): from sending the request until the first streamed token.</item>
    /// <item><b>tool</b>: from the call arriving until its result is sent (an order that waits for an outcome counts in full).</item>
    /// </list>
    /// </summary>
    public sealed class PilotThoughts
    {
        public static PilotThoughts Instance { get; } = new PilotThoughts();

        public const int MaxEntries = 600;

        readonly List<ThoughtEntry> entries = new List<ThoughtEntry>();
        int nextId = 1;
        long stateSince = Stopwatch.GetTimestamp();
        long turnStart = -1;
        long callStart = -1;

        public IReadOnlyList<ThoughtEntry> Entries => entries;

        /// <summary>The last picture the model was shown (camera mode), decoded for the HUD, and a counter that moves with it.</summary>
        public Texture2D View { get; private set; }
        public int ViewVersion { get; private set; }
        public string ViewCaption { get; private set; } = "";

        public void SetView(byte[] jpeg, string caption)
        {
            if (jpeg == null || jpeg.Length == 0)
                return;
            View ??= new Texture2D(2, 2, TextureFormat.RGB24, false) { hideFlags = HideFlags.DontSave };
            if (!ImageConversion.LoadImage(View, jpeg))
                return;
            ViewCaption = caption ?? "";
            ViewVersion++;
            Version++;
        }

        public void ClearView()
        {
            if (View != null)
                UnityEngine.Object.DestroyImmediate(View);
            View = null;
            ViewCaption = "";
            ViewVersion++;
            Version++;
        }
        /// <summary>Bumped on every change; the HUD redraws when it moves.</summary>
        public int Version { get; private set; }
        public LiveState State { get; private set; } = LiveState.Idle;
        /// <summary>"MCP · Claude Code" or "API · &lt;model&gt;".</summary>
        public string Source { get; set; } = "MCP · Claude Code";
        public float StateSeconds => Seconds(stateSince, Stopwatch.GetTimestamp());

        public int Turns { get; private set; }
        public float LastModelSeconds { get; private set; }
        public float AverageModelSeconds => Turns > 0 ? (float)(totalModel / Turns) : 0f;
        public float LastFirstTokenSeconds { get; private set; } = -1f;
        public float AverageFirstTokenSeconds => firstTokens > 0 ? (float)(firstTokenTotal / firstTokens) : 0f;
        double firstTokenTotal;
        int firstTokens;
        public float LastToolSeconds { get; private set; } = -1f;
        public int LastOutputTokens { get; private set; }
        double totalModel;

        static float Seconds(long from, long to) => (float)((to - from) / (double)Stopwatch.Frequency);

        void Touch() => Version++;

        void SetState(LiveState s)
        {
            if (State == s)
                return;
            State = s;
            stateSince = Stopwatch.GetTimestamp();
            Touch();
        }

        public void Clear()
        {
            entries.Clear();
            Turns = 0;
            totalModel = 0;
            firstTokenTotal = 0;
            firstTokens = 0;
            LastModelSeconds = 0;
            LastFirstTokenSeconds = -1f;
            LastToolSeconds = -1f;
            LastOutputTokens = 0;
            turnStart = callStart = -1;
            ClearView();
            SetState(LiveState.Idle);
            Touch();
        }

        // --- entries ------------------------------------------------------------------------------------------

        public ThoughtEntry Add(ThoughtKind kind, string text)
        {
            var e = new ThoughtEntry { Id = nextId++, Kind = kind, At = Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency };
            e.Set(text ?? "");
            Push(e);
            return e;
        }

        /// <summary>A streaming entry (a thinking or text block still arriving); fill it with <see cref="Append"/>, close it with <see cref="End"/>.</summary>
        public ThoughtEntry Begin(ThoughtKind kind)
        {
            var e = new ThoughtEntry { Id = nextId++, Kind = kind, At = Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency, Streaming = true };
            Push(e);
            return e;
        }

        public void Append(ThoughtEntry e, string delta)
        {
            if (e == null || string.IsNullOrEmpty(delta))
                return;
            e.Append(delta);
            Touch();
        }

        public void End(ThoughtEntry e)
        {
            if (e == null)
                return;
            e.Streaming = false;
            Touch();
        }

        void Push(ThoughtEntry e)
        {
            entries.Add(e);
            if (entries.Count > MaxEntries)
                entries.RemoveAt(0);
            Touch();
        }

        // --- timing: MCP route (one hook pair per tool call) -----------------------------------------------------

        /// <summary>An MCP tool call arrived: the model's turn that led to it is over.</summary>
        public void CallReceived()
        {
            var now = Stopwatch.GetTimestamp();
            if (turnStart >= 0)
                FinishModelTurn(Seconds(turnStart, now));
            turnStart = -1;
            callStart = now;
            SetState(LiveState.Acting);
        }

        /// <summary>The tool's result goes back to the model: its next turn starts.</summary>
        public void ResultReturned()
        {
            var now = Stopwatch.GetTimestamp();
            if (callStart >= 0)
                LastToolSeconds = Seconds(callStart, now);
            callStart = -1;
            turnStart = now;
            SetState(LiveState.Thinking);
        }

        // --- timing: API route ----------------------------------------------------------------------------------

        public void RequestSent()
        {
            turnStart = Stopwatch.GetTimestamp();
            LastFirstTokenSeconds = -1f;
            SetState(LiveState.Thinking);
        }

        public void FirstToken()
        {
            if (turnStart >= 0 && LastFirstTokenSeconds < 0f)
            {
                LastFirstTokenSeconds = Seconds(turnStart, Stopwatch.GetTimestamp());
                firstTokenTotal += LastFirstTokenSeconds;
                firstTokens++;
            }
            SetState(LiveState.Streaming);
        }

        public void StreamFinished(int outputTokens)
        {
            if (turnStart >= 0)
                FinishModelTurn(Seconds(turnStart, Stopwatch.GetTimestamp()));
            turnStart = -1;
            LastOutputTokens = outputTokens;
            SetState(LiveState.Acting);
        }

        public void ToolStarted() => callStart = Stopwatch.GetTimestamp();

        public void ToolFinished()
        {
            if (callStart >= 0)
                LastToolSeconds = Seconds(callStart, Stopwatch.GetTimestamp());
            callStart = -1;
            Touch();
        }

        public void GoIdle()
        {
            turnStart = callStart = -1;
            SetState(LiveState.Idle);
        }

        void FinishModelTurn(float seconds)
        {
            Turns++;
            LastModelSeconds = seconds;
            totalModel += seconds;
            Touch();
        }

        // --- pilot events --------------------------------------------------------------------------------------

        ClaudePilot attached;

        /// <summary>Logs the pilot's orders (with the note as the stated reason) and attention events from either route.</summary>
        public void Attach(ClaudePilot pilot)
        {
            if (attached == pilot)
                return;
            Detach();
            attached = pilot;
            if (pilot == null)
                return;
            pilot.OrderChanged += OnOrder;
            pilot.AttentionRaised += OnAttention;
        }

        public void Detach()
        {
            if (attached == null)
                return;
            attached.OrderChanged -= OnOrder;
            attached.AttentionRaised -= OnAttention;
            attached = null;
        }

        PilotOrder lastLoggedOrder;

        void OnOrder(ClaudePilot p, PilotOrder o)
        {
            // the event fires again when the order ends: log each order once (by object: ids restart with every pilot)
            if (o == null || ReferenceEquals(o, lastLoggedOrder))
                return;
            lastLoggedOrder = o;
            // Through the API agent the reasoning is streamed separately; a note is the model's own one-line reason in either route.
            if (!string.IsNullOrEmpty(o.Note) && Source.StartsWith("MCP", StringComparison.Ordinal))
                Add(ThoughtKind.Think, o.Note);
            Add(ThoughtKind.Call, $"#{o.Id} {o.Describe()}");
        }

        void OnAttention(ClaudePilot p)
        {
            if (p == null || string.IsNullOrEmpty(p.AttentionCode) || p.AttentionCode == "released")
                return;
            Add(ThoughtKind.Event, $"{p.AttentionCode}: {p.AttentionDetail}");
        }
    }
}
