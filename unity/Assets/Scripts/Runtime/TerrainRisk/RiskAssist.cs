using System;
using UnityEngine;

namespace BMB
{
    public enum RiskAssistMode { Off, Privileged, Rgb }

    /// <summary>
    /// The game's terrain-risk assist (docs/unity_handoff.md §12, §14.6) on the player's robot: a <see cref="TerrainRiskGuard"/>
    /// whose visible-ice input is switched from the HUD (Off / privileged ice map / camera), and the forward heat map drawn on
    /// the ground in front of the robot (risk of falling within 0.5 s, 3.1 × 2.1 m; the slowdown corridor is brighter).
    /// Added lazily by the HUD button, so scenes without it pay nothing.
    /// </summary>
    public sealed class RiskAssist : MonoBehaviour
    {
        Go2Controller controller;
        RgbCamera camera;
        TerrainRiskRunner runner;
        TerrainRiskGuard guard;
        RgbIceSensor sensor;
        RiskAssistMode mode;
        Mesh mesh;
        Texture2D texture;
        MeshRenderer view;
        Color32[] pixels;

        public RiskAssistMode Mode => mode;
        public TerrainRiskGuard Guard => guard;
        /// <summary>Show the heat map on the ground.</summary>
        public bool ShowHeatMap { get; set; } = true;
        public float LastValue => guard?.LastValue ?? 0f;
        public float Threshold => guard?.Threshold ?? 0f;
        public bool Slowing => controller != null && controller.Response != null && mode != RiskAssistMode.Off && controller.Response.IsCautious(controller.EpisodeStep);

        public static RiskAssist For(Go2Controller c)
        {
            var a = c.GetComponent<RiskAssist>();
            if (a == null)
            {
                a = c.gameObject.AddComponent<RiskAssist>();
                a.controller = c;
            }
            return a;
        }

        /// <summary>Off → privileged → camera → off.</summary>
        public void Cycle() => SetMode((RiskAssistMode)(((int)mode + 1) % 3));

        public void SetMode(RiskAssistMode m)
        {
            if (controller == null || !controller.Initialized || controller.WorldModelSpecPolicy() == null)
            {
                mode = RiskAssistMode.Off;
                return;
            }
            mode = m;
            if (m == RiskAssistMode.Off)
            {
                if (guard != null)
                    guard.Enabled = false;
                SetViewActive(false);
                return;
            }
            EnsureGuard();
            guard.Enabled = true;
            if (m == RiskAssistMode.Privileged)
                guard.Source = RiskIceSource.Privileged;
            else
            {
                sensor ??= new RgbIceSensor(camera, controller.Interface, RgbIceMode.Model);
                guard.Sensor = sensor;
                guard.Source = RiskIceSource.Rgb;
            }
            sensor?.Reset();
        }

        void EnsureGuard()
        {
            if (guard != null)
                return;
            var itf = controller.Interface;
            camera = RgbCamera.Attach(controller.Body.transform, itf);
            runner = TerrainRiskRunner.Load(itf);
            guard = new TerrainRiskGuard(controller, camera, controller.Zones, RiskIceSource.Privileged, runner);
        }

        // --- whole-level danger map (§12.3) ---------------------------------------------------------------------------------

        public const float DangerHalfSize = 12f;   // m: the map covers a square of 2 × this around the robot
        Mesh dangerMesh;
        MeshRenderer dangerView;
        Texture2D dangerTexture;

        public bool DangerMapShown => dangerView != null && dangerView.enabled;

        /// <summary>
        /// Computes the danger map of the square around the robot (max over 4 headings, at the robot's current command speed
        /// and policy) and draws it on the ground, or hides it if it is shown. A few seconds on CPU: on demand only.
        /// </summary>
        public void ToggleDangerMap()
        {
            if (DangerMapShown)
            {
                dangerView.enabled = false;
                return;
            }
            if (controller == null || !controller.Initialized || controller.WorldModelSpecPolicy() == null)
                return;
            EnsureGuard();
            var itf = controller.Interface;
            var res = itf.TerrainRisk.Resolution;
            var n = Mathf.RoundToInt(2f * DangerHalfSize / res) + 1;
            var origin = controller.Body.BasePosition;
            var mask = LayerMask.GetMask(SimSettings.TerrainLayer);
            var height = new float[n * n];
            var ice = new float[n * n];
            var zones = controller.Zones;
            var ground = origin.y - controller.BaseHeight;
            for (var j = 0; j < n; j++)
                for (var i = 0; i < n; i++)
                {
                    // grid x = world +z (the policy frame at yaw 0 is Unity +z forward), grid y = Unity −x (left)
                    var p = new Vector3(origin.x - (j - n / 2) * res, origin.y + 50f, origin.z + (i - n / 2) * res);
                    if (Physics.Raycast(p, Vector3.down, out var hit, 200f, mask, QueryTriggerInteraction.Ignore))
                    {
                        height[j * n + i] = hit.point.y;
                        if (mode == RiskAssistMode.Privileged && zones != null && zones.KindAt(hit.point) == FrictionZones.KindVisibleIce)
                            ice[j * n + i] = 1f;
                    }
                    else
                        height[j * n + i] = ground;
                }
            var cond = runner.Cond(new Vector3(0.6f, 0f, 0f), controller.WorldModelSpecPolicy());
            var risk = LevelRiskMap.Compute(runner, height, mode == RiskAssistMode.Off ? null : ice, n, cond);
            var m = n - 2 * LevelRiskMap.Border;
            if (dangerView == null)
            {
                var go = new GameObject("RiskDangerMap") { hideFlags = HideFlags.DontSave };
                dangerMesh = new Mesh { name = "RiskDangerMap" };
                go.AddComponent<MeshFilter>().sharedMesh = dangerMesh;
                dangerView = go.AddComponent<MeshRenderer>();
                RgbCamera.HiddenOnCapture.Add(dangerView);
                dangerView.sharedMaterial = new Material(Shader.Find("Sprites/Default")) { hideFlags = HideFlags.DontSave };
                dangerView.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                dangerView.receiveShadows = false;
            }
            if (dangerTexture == null || dangerTexture.width != m)
            {
                if (dangerTexture != null)
                    DestroyImmediate(dangerTexture);
                dangerTexture = new Texture2D(m, m, TextureFormat.RGBA32, false) { filterMode = FilterMode.Bilinear, wrapMode = TextureWrapMode.Clamp, hideFlags = HideFlags.DontSave };
                dangerView.sharedMaterial.mainTexture = dangerTexture;
            }
            var px = new Color32[m * m];
            for (var k = 0; k < px.Length; k++)
            {
                var v = Mathf.Clamp01(Mathf.Sqrt(risk[k] * 2f));
                var c = Color.Lerp(new Color(0.15f, 0.8f, 0.45f), v < 0.5f ? new Color(1f, 0.85f, 0.2f) : new Color(1f, 0.2f, 0.15f), v < 0.5f ? v * 2f : (v - 0.5f) * 2f);
                px[k] = new Color(c.r, c.g, c.b, 0.08f + 0.5f * v);
            }
            dangerTexture.SetPixels32(px);
            dangerTexture.Apply(false);
            // output cell (i, j) is the input cell (i + 8, j + 8): world (z = origin.z + (i + 8 − n/2)·res, x = origin.x − (j + 8 − n/2)·res)
            float Wz(float i) => origin.z + (i + LevelRiskMap.Border - n / 2) * res;
            float Wx(float j) => origin.x - (j + LevelRiskMap.Border - n / 2) * res;
            var y = ground + 0.035f;
            Vector3 P(float i, float j) => new Vector3(Wx(j - 0.5f), y, Wz(i - 0.5f));
            dangerMesh.Clear();
            dangerMesh.vertices = new[] { P(0, 0), P(m, 0), P(m, m), P(0, m) };
            dangerMesh.uv = new[] { new Vector2(0, 0), new Vector2(1, 0), new Vector2(1, 1), new Vector2(0, 1) };
            dangerMesh.triangles = new[] { 0, 1, 2, 0, 2, 3 };
            dangerMesh.RecalculateBounds();
            dangerView.enabled = true;
        }

        void SetViewActive(bool on)
        {
            if (view != null)
                view.enabled = on;
        }

        void LateUpdate()
        {
            if (mode == RiskAssistMode.Off || guard == null || guard.LastRisk == null || !ShowHeatMap)
            {
                SetViewActive(false);
                return;
            }
            EnsureView();
            UpdateTexture();
            UpdateMesh();
            view.enabled = true;
        }

        void EnsureView()
        {
            if (view != null)
                return;
            var go = new GameObject("RiskHeatMap") { hideFlags = HideFlags.DontSave };
            mesh = new Mesh { name = "RiskHeatMap" };
            go.AddComponent<MeshFilter>().sharedMesh = mesh;
            view = go.AddComponent<MeshRenderer>();
            RgbCamera.HiddenOnCapture.Add(view);
            texture = new Texture2D(guard.MapNx, guard.MapNy, TextureFormat.RGBA32, false) { filterMode = FilterMode.Bilinear, wrapMode = TextureWrapMode.Clamp, hideFlags = HideFlags.DontSave };
            pixels = new Color32[guard.MapNx * guard.MapNy];
            var mat = new Material(Shader.Find("Sprites/Default")) { hideFlags = HideFlags.DontSave, mainTexture = texture };
            view.sharedMaterial = mat;
            view.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            view.receiveShadows = false;
        }

        void UpdateTexture()
        {
            var risk = guard.LastRisk;
            var corridor = guard.LastCorridor;
            for (var k = 0; k < pixels.Length; k++)
            {
                var v = Mathf.Clamp01(Mathf.Sqrt(risk[k] * 2f));   // the slowdown thresholds are ~1 %: stretch the low end
                var c = Color.Lerp(new Color(0.15f, 0.8f, 0.45f), v < 0.5f ? new Color(1f, 0.85f, 0.2f) : new Color(1f, 0.2f, 0.15f), v < 0.5f ? v * 2f : (v - 0.5f) * 2f);
                var a = (0.10f + 0.5f * v) * (corridor != null && corridor[k] ? 1.5f : 0.7f);
                pixels[k] = new Color(c.r, c.g, c.b, Mathf.Clamp01(a));
            }
            texture.SetPixels32(pixels);
            texture.Apply(false);
        }

        void UpdateMesh()
        {
            var root = controller.Body.Root.transform;
            var spec = controller.Interface.TerrainRisk;
            var fwd = Vector3.ProjectOnPlane(root.forward, Vector3.up).normalized;
            var left = -Vector3.Cross(Vector3.up, fwd);
            var y = root.position.y - controller.BaseHeight + 0.04f;
            var (x0, y0) = spec.CellCentre(0, 0);
            var half = spec.Resolution * 0.5f;
            float xa = x0 - half, xb = x0 + spec.Resolution * (spec.OutNx - 1) + half;
            float ya = y0 - half, yb = y0 + spec.Resolution * (spec.OutNy - 1) + half;
            Vector3 P(float x, float yy) { var p = root.position + fwd * x + left * yy; p.y = y; return p; }
            mesh.Clear();
            mesh.vertices = new[] { P(xa, ya), P(xb, ya), P(xb, yb), P(xa, yb) };
            mesh.uv = new[] { new Vector2(0, 0), new Vector2(1, 0), new Vector2(1, 1), new Vector2(0, 1) };
            mesh.triangles = new[] { 0, 2, 1, 0, 3, 2 };   // viewed from above (left = −Cross(up, fwd)): clockwise from +y
            mesh.RecalculateBounds();
        }

        void OnDestroy()
        {
            guard?.Dispose();
            sensor?.Dispose();
            runner?.Dispose();
            if (view != null)
            {
                RgbCamera.HiddenOnCapture.Remove(view);
                DestroyImmediate(view.gameObject);
            }
            if (dangerView != null)
            {
                RgbCamera.HiddenOnCapture.Remove(dangerView);
                DestroyImmediate(dangerView.gameObject);
            }
        }
    }
}
