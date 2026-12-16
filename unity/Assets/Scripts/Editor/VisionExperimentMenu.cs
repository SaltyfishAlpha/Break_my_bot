using System.Collections.Generic;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace BMB.Editor
{
    /// <summary>
    /// <c>BMB/Eval/Vision experiment</c>: starts the MAP-vs-CAMERA runs (VisionExperiment) from the editor. The runs need Play mode
    /// in the Playground scene; a menu item opens it, enters Play and starts the run once the scene is up.
    /// </summary>
    [InitializeOnLoad]
    public static class VisionExperimentMenu
    {
        const string PendingKey = "BMB.VisionExperiment.Pending";

        static VisionExperimentMenu() => EditorApplication.playModeStateChanged += OnPlayMode;

        static void Queue(string which)
        {
            if (which != "calibrate" && which != "ladder_check" && string.IsNullOrEmpty(ClaudeApiAgent.ResolveKey()))
            {
                Debug.LogError("[BMB] vision experiment: no API key (ANTHROPIC_API_KEY, or the first line of ~/.anthropic/api_key)");
                return;
            }
            SessionState.SetString(PendingKey, which);
            if (EditorApplication.isPlaying)
                Start(which);
            else
            {
                if (EditorSceneManager.GetActiveScene().path != PlaygroundScene.ScenePath)
                    EditorSceneManager.OpenScene(PlaygroundScene.ScenePath, OpenSceneMode.Single);
                EditorApplication.EnterPlaymode();
            }
        }

        static void OnPlayMode(PlayModeStateChange change)
        {
            if (change != PlayModeStateChange.EnteredPlayMode)
                return;
            var which = SessionState.GetString(PendingKey, "");
            if (!string.IsNullOrEmpty(which))
                EditorApplication.delayCall += () => Start(which);
        }

        static void Start(string which)
        {
            SessionState.EraseString(PendingKey);
            var pilot = Object.FindFirstObjectByType<ClaudePilot>();
            if (pilot == null || pilot.Controller == null || !pilot.Controller.Initialized)
            {
                Debug.LogError("[BMB] vision experiment: no running pilot in the scene");
                return;
            }
            var o = new VisionExperiment.Options();
            switch (which)
            {
                case "calibrate":   // no model: how hard is the level, is it solvable
                    o.Conditions = VisionExperiment.Baselines();
                    o.Layouts = 10;
                    o.Label = "calibration, no model";
                    o.OutDir = System.IO.Path.Combine(VisionExperiment.DefaultOutDir, "calibration");
                    break;
                case "haiku":       // the experiment: same model, only the eyes differ
                    o.Conditions = new List<VisionExperiment.Condition>
                    {
                        VisionExperiment.Llm("MAP · Haiku 5.5", ClaudeApiAgent.VisionMode.Map, 3),
                        VisionExperiment.Llm("CAMERA · Haiku 5.5", ClaudeApiAgent.VisionMode.Camera, 3),
                    };
                    o.Layouts = 8;
                    o.Reps = 2;
                    o.Label = "haiku-5-5 low effort";
                    break;
                case "quick":       // plumbing check: one layout, one rep
                    o.Conditions = new List<VisionExperiment.Condition>
                    {
                        VisionExperiment.Llm("MAP · Haiku 5.5", ClaudeApiAgent.VisionMode.Map, 3),
                        VisionExperiment.Llm("CAMERA · Haiku 5.5", ClaudeApiAgent.VisionMode.Camera, 3),
                    };
                    o.Layouts = 1;
                    o.Label = "quick check";
                    o.OutDir = System.IO.Path.Combine(VisionExperiment.DefaultOutDir, "quick");
                    break;
                case "ladder_check":   // no model: is every level solvable, does a blind walk fail more as the levels rise
                    o.Conditions = new List<VisionExperiment.Condition>
                    {
                        new VisionExperiment.Condition { Name = "straight", Pilot = "straight" },
                        new VisionExperiment.Condition { Name = "planner", Pilot = "planner" },
                    };
                    o.LevelNumbers = new[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
                    o.SeedsPerLevel = 5;
                    o.TimeScale = 5f;
                    o.Label = "ladder check, no model";
                    o.OutDir = System.IO.Path.Combine(VisionExperiment.DefaultOutDir, "ladder_check");
                    break;
                case "bigger_models":   // the rest of the formal experiment: Sonnet 5.5 and Opus 5.5, map and camera, the same 8 layouts
                    o.Conditions = new List<VisionExperiment.Condition>
                    {
                        VisionExperiment.Llm("MAP · Sonnet 5.5", ClaudeApiAgent.VisionMode.Map, 2),
                        VisionExperiment.Llm("CAMERA · Sonnet 5.5", ClaudeApiAgent.VisionMode.Camera, 2),
                        VisionExperiment.Llm("MAP · Opus 5.5", ClaudeApiAgent.VisionMode.Map, 0),
                        VisionExperiment.Llm("CAMERA · Opus 5.5", ClaudeApiAgent.VisionMode.Camera, 0),
                    };
                    o.Layouts = 8;
                    o.Reps = 2;
                    o.Label = "sonnet-5-5 low, opus-5-5 medium";
                    o.OutDir = System.IO.Path.Combine(VisionExperiment.DefaultOutDir, "bigger_models");
                    break;
                case "ladder_haiku":    // the ten levels with Haiku, map and camera
                    o.Conditions = new List<VisionExperiment.Condition>
                    {
                        VisionExperiment.Llm("MAP · Haiku 5.5", ClaudeApiAgent.VisionMode.Map, 3),
                        VisionExperiment.Llm("CAMERA · Haiku 5.5", ClaudeApiAgent.VisionMode.Camera, 3),
                    };
                    o.LevelNumbers = new[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
                    o.SeedsPerLevel = 3;
                    o.Label = "ladder, haiku-5-5 low effort";
                    o.OutDir = System.IO.Path.Combine(VisionExperiment.DefaultOutDir, "ladder_haiku");
                    break;
                case "opus_map":    // a reference: the strongest model with the map
                    o.Conditions = new List<VisionExperiment.Condition> { VisionExperiment.Llm("MAP · Opus 5.5", ClaudeApiAgent.VisionMode.Map, 0) };
                    o.Layouts = 8;
                    o.Reps = 2;
                    o.Label = "opus-5-5 medium effort, map only";
                    o.OutDir = System.IO.Path.Combine(VisionExperiment.DefaultOutDir, "opus_map");
                    break;
                default:
                    return;
            }
            VisionExperiment.Begin(pilot, o);
            Debug.Log($"[BMB] vision experiment '{which}' started: {o.Conditions.Count} conditions × {o.Layouts} layouts × {o.Reps} reps");
        }

        [MenuItem("BMB/Eval/Vision experiment/Calibrate the level (no model, 10 layouts)")]
        static void Calibrate() => Queue("calibrate");

        [MenuItem("BMB/Eval/Vision experiment/Quick check (Haiku, MAP and CAMERA, 1 layout)")]
        static void QuickCheck() => Queue("quick");

        [MenuItem("BMB/Eval/Vision experiment/MAP vs CAMERA (Haiku 5.5, 8 layouts × 2)")]
        static void Haiku() => Queue("haiku");

        [MenuItem("BMB/Eval/Vision experiment/Ladder: check the ten levels (no model)")]
        static void LadderCheck() => Queue("ladder_check");

        [MenuItem("BMB/Eval/Vision experiment/Formal, the rest: Sonnet 5.5 and Opus 5.5, map and camera (64 runs)")]
        static void BiggerModels() => Queue("bigger_models");

        [MenuItem("BMB/Eval/Vision experiment/Ladder: ten levels with Haiku 5.5, map and camera (60 runs)")]
        static void LadderHaiku() => Queue("ladder_haiku");

        [MenuItem("BMB/Eval/Vision experiment/Reference: MAP with Opus 5.5 (8 layouts × 2)")]
        static void OpusMap() => Queue("opus_map");

        [MenuItem("BMB/Eval/Vision experiment/Stop")]
        static void Stop()
        {
            var e = Object.FindFirstObjectByType<VisionExperiment>();
            if (e != null)
                e.Cancel();
        }
    }
}
