using System.Collections;
using System.Collections.Generic;
using System.IO;
using Newtonsoft.Json;
using UnityEngine;

namespace BMB
{
    /// <summary>
    /// Pictures and data of the ten levels for the report (report/material/levels): for each level, one seed, built in the Playground
    /// exactly as the experiments build it, then (1) a top-down picture of the whole level, (2) a third-person view from behind the robot,
    /// (3) what the robot's front camera shows at the start (the picture the CAMERA pilot gets), and (4) the layout as JSON. The player's
    /// overlays are switched off. Runs in Play mode.
    /// </summary>
    public sealed class VisionShots : MonoBehaviour
    {
        public static string DefaultDir => Path.Combine(RepoPaths.RepoRoot, "report", "material", "levels");

        public bool Running { get; private set; }
        public string Status { get; private set; } = "idle";

        ClaudePilot pilot;
        string dir;

        public static VisionShots Begin(ClaudePilot pilot, int seed = 1, string dir = null, int[] levels = null)
        {
            var s = pilot.GetComponent<VisionShots>() ?? pilot.gameObject.AddComponent<VisionShots>();
            s.pilot = pilot;
            s.dir = dir ?? DefaultDir;
            s.StartCoroutine(s.Run(seed, levels ?? new[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }));
            return s;
        }

        sealed class LevelJson
        {
            public int level;
            public string name;
            public int seed;
            public bool hard_mode;
            public float[] goal;
            public string description;
            public List<object> hazards = new List<object>();
            public List<object> events = new List<object>();
        }

        IEnumerator Run(int seed, int[] levels)
        {
            Running = true;
            var c = pilot.Controller;
            var m = pilot.Manager;
            var images = Path.Combine(dir, "images");
            Directory.CreateDirectory(images);
            var saved = (Time.timeScale, m.HardMode);
            var all = new List<LevelJson>();
            foreach (var level in levels)
            {
                Status = $"level {level}";
                if (pilot.Engaged)
                    pilot.Release();
                Time.timeScale = 1f;
                c.ResetRobot();
                yield return new WaitForSecondsRealtime(0.8f);
                var layout = VisionLevels.Make(level, seed);
                m.HardMode = layout.HardMode;
                var origin = c.Body.BasePosition;
                var forward = Vector3.ProjectOnPlane(c.Body.BaseRotation * Vector3.forward, Vector3.up).normalized;
                layout.Apply(m, origin, forward);
                yield return new WaitForSecondsRealtime(0.6f);

                var stem = $"level_{level:00}_{VisionLevels.Names[level].ToLowerInvariant().Replace(' ', '_').Replace('+', 'p')}";
                File.WriteAllBytes(Path.Combine(images, stem + "_overview.png"), Overview(layout, origin, forward));
                File.WriteAllBytes(Path.Combine(images, stem + "_view.png"), Behind(layout, origin, forward));
                using (var eyes = new RgbCameraEyes(c))
                    File.WriteAllBytes(Path.Combine(images, stem + "_front.jpg"), eyes.CaptureJpeg());

                var j = new LevelJson { level = level, name = VisionLevels.Names[level], seed = seed, hard_mode = layout.HardMode, goal = new[] { layout.Goal.x, layout.Goal.y }, description = layout.Describe() };
                foreach (var h in layout.Hazards)
                    j.hazards.Add(new { kind = h.Kind.ToString().ToLowerInvariant(), centre = new[] { h.Centre.x, h.Centre.y }, size = new[] { h.Size.x, h.Size.y }, radius = h.Radius, height = h.Height, mu = h.Mu, steps = h.Steps, slope_deg = h.SlopeDeg });
                foreach (var e in layout.Events)
                    j.events.Add(new { kind = e.Kind.ToString().ToLowerInvariant(), by_time = e.ByTime, at = e.At, vec = new[] { e.Vec.x, e.Vec.y }, value = e.Value, seconds = e.Seconds, text = e.ToString() });
                all.Add(j);
            }
            File.WriteAllText(Path.Combine(dir, "levels.json"), JsonConvert.SerializeObject(all, Formatting.Indented));
            m.ClearObstacles();
            m.ClearFriction();
            m.HardMode = saved.HardMode;
            Time.timeScale = saved.timeScale <= 0f ? 1f : saved.timeScale;
            Running = false;
            Status = "done";
            Debug.Log($"[BMB] level material written to {dir}");
        }

        /// <summary>
        /// The whole level from high behind the start, looking down the way at about 50°: straight down the light leaves walls, pits
        /// and steps without shading, so a little perspective shows what is raised and what is sunk.
        /// </summary>
        byte[] Overview(VisionLayout layout, Vector3 origin, Vector3 forward)
        {
            var g = layout.Goal.x;
            var position = origin - forward * (g * 0.25f + 1.5f) + Vector3.up * (g * 0.95f + 3f);
            var target = origin + forward * (g * 0.5f);
            return Render(position, Quaternion.LookRotation(target - position, Vector3.up), false, 0f, 50f, 1280, 960, false);
        }

        /// <summary>Third person: behind and above the robot, looking along the way to the goal.</summary>
        byte[] Behind(VisionLayout layout, Vector3 origin, Vector3 forward)
        {
            var position = origin - forward * 3.2f + Vector3.up * 2.6f;
            var target = origin + forward * Mathf.Min(layout.Goal.x * 0.55f, 7f);
            return Render(position, Quaternion.LookRotation(target - position, Vector3.up), false, 0f, 62f, 1280, 720, false);
        }

        byte[] Render(Vector3 position, Quaternion rotation, bool orthographic, float orthoSize, float fov, int width, int height, bool topDown)
        {
            var go = new GameObject("LevelShot") { hideFlags = HideFlags.HideAndDontSave };
            var cam = go.AddComponent<Camera>();
            cam.transform.SetPositionAndRotation(position, rotation);
            cam.orthographic = orthographic;
            if (orthographic)
                cam.orthographicSize = orthoSize;
            else
                cam.fieldOfView = fov;
            cam.nearClipPlane = 0.1f;
            cam.farClipPlane = 200f;
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = topDown ? new Color(0.78f, 0.82f, 0.88f) : new Color(0.6f, 0.75f, 0.95f);
            var rt = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
            cam.targetTexture = rt;
            cam.enabled = false;
            var overlays = new List<Renderer>();
            RgbCameraEyes.CollectOverlays(overlays);
            var state = new List<bool>();
            foreach (var r in overlays)
            {
                state.Add(r.enabled);
                r.enabled = false;
            }
            cam.Render();
            for (var i = 0; i < overlays.Count; i++)
                if (overlays[i] != null)
                    overlays[i].enabled = state[i];
            var previous = RenderTexture.active;
            RenderTexture.active = rt;
            var tex = new Texture2D(width, height, TextureFormat.RGB24, false);
            tex.ReadPixels(new Rect(0, 0, width, height), 0, 0, false);
            tex.Apply();
            RenderTexture.active = previous;
            var png = tex.EncodeToPNG();
            Object.DestroyImmediate(tex);
            rt.Release();
            Object.DestroyImmediate(rt);
            Object.DestroyImmediate(go);
            return png;
        }
    }
}
