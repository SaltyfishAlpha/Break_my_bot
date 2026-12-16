using System;
using UnityEngine;

namespace BMB
{
    public enum RgbIceMode
    {
        /// <summary>The TinySeg model (go2_rgb_ice.onnx): P(visible ice) above rgb_ice.threshold.</summary>
        Model,
        /// <summary>The colour-threshold baseline (the HSV box fitted on the round-1 training split): binary, memory P above 0.5.</summary>
        Colour,
    }

    /// <summary>
    /// The robot's visible-ice sense (docs/unity_handoff.md §14.6): every rgb_ice.rate_hz frame render the front camera, run
    /// the model (or the colour box), project the terrain-risk window points into the image (view and occlusion tests), keep
    /// the closest observations in a world-fixed memory and read the ice channel back. It replaces terrain_risk's privileged
    /// visible-ice input; nothing here produces actions.
    /// </summary>
    public sealed class RgbIceSensor : IDisposable
    {
        /// <summary>The HSV box of experiments/w9_rgb_ice/results.json (colour baseline): hue within hw of hc (circular), s ≥ s_min, v ≥ v_min.</summary>
        public const float ColourHue = 0.7083333f, ColourHueWidth = 0.08f, ColourSatMin = 0.05f, ColourValMin = 0.4f;

        readonly RgbCamera cam;
        readonly RgbIceRunner runner;     // shared between robots; null in Colour mode
        readonly RgbIceProjection proj;
        readonly RgbIceSpec spec;
        readonly bool ownsRunner;
        double[] p, range;
        bool[] seen;
        float[] colourMap;

        public RgbIceMode Mode { get; set; }
        public IceMemoryMap Memory { get; }
        /// <summary>Memory P above this is ice: rgb_ice.threshold for the model, 0.5 for the colour box.</summary>
        public double Threshold => Mode == RgbIceMode.Model ? spec.Threshold : 0.5;
        /// <summary>P(visible ice) map of the last frame (the model's class-1 map, or the colour mask) and its size.</summary>
        public float[] LastMap { get; private set; }
        public int MapHeight { get; private set; }
        public int MapWidth { get; private set; }
        /// <summary>Window points observed in the last frame.</summary>
        public int LastObserved { get; private set; }

        public RgbIceSensor(RgbCamera camera, RobotInterface itf, RgbIceMode mode, RgbIceRunner sharedRunner = null)
        {
            cam = camera;
            spec = itf.RgbIce ?? throw new InvalidOperationException("robot_interface.yaml has no rgb_ice");
            Mode = mode;
            proj = new RgbIceProjection(spec.Camera);
            Memory = new IceMemoryMap(spec.Memory);
            runner = sharedRunner;
            if (runner == null && mode == RgbIceMode.Model)
            {
                runner = RgbIceRunner.Load(itf);
                ownsRunner = true;
            }
        }

        public void Reset() => Memory.Reset();

        /// <summary>
        /// One frame at time <paramref name="t"/> (seconds since the episode start). <paramref name="win"/> is the terrain-risk
        /// window at the base (heights, occlusion); <paramref name="basePos"/>, <paramref name="baseR"/> the base pose in the
        /// Isaac frame; <paramref name="pts"/> the window points (Isaac frame, [ny · nx · 3]). Returns the ice channel [ny · nx].
        /// </summary>
        public float[] Update(RgbWindow win, double[] pts, double[] basePos, double[] baseR, double t, float[] iceOut = null)
        {
            var image = cam.Capture();
            float[] map;
            int h, w;
            if (Mode == RgbIceMode.Model)
            {
                var probs = runner.Run(image);
                h = runner.OutHeight;
                w = runner.OutWidth;
                map = new float[h * w];
                Array.Copy(probs, h * w, map, 0, h * w);   // class 1 = visible ice
            }
            else
            {
                h = cam.Height;
                w = cam.Width;
                colourMap = ColourMask(image, w, h, colourMap);
                map = colourMap;
            }
            LastMap = map;
            MapHeight = h;
            MapWidth = w;

            var n = pts.Length / 3;
            if (p == null || p.Length != n)
            {
                p = new double[n];
                range = new double[n];
                seen = new bool[n];
            }
            var occluded = new bool[n];
            for (var k = 0; k < n; k++)
                occluded[k] = win.Occluded[k] != 0;
            proj.CameraPose(basePos, baseR, out var camPos, out var camR);
            proj.Observe(camPos, camR, pts, map, h, w, occluded, p, range, seen);
            var observed = 0;
            for (var k = 0; k < n; k++)
                observed += seen[k] ? 1 : 0;
            LastObserved = observed;
            Memory.Update(pts, p, range, seen, t);

            iceOut ??= new float[n];
            var thr = Threshold;
            for (var k = 0; k < n; k++)
                iceOut[k] = Memory.IceChannel(pts[3 * k], pts[3 * k + 1], thr);
            return iceOut;
        }

        /// <summary>The colour box on an image [h, w, 3] uint8 (rows top first): 1.0 where the pixel is "ice coloured".</summary>
        public static float[] ColourMask(byte[] rgb, int w, int h, float[] into = null)
        {
            var mask = into != null && into.Length == w * h ? into : new float[w * h];
            for (var i = 0; i < w * h; i++)
            {
                float r = rgb[i * 3] / 255f, g = rgb[i * 3 + 1] / 255f, b = rgb[i * 3 + 2] / 255f;
                var mx = Mathf.Max(r, Mathf.Max(g, b));
                var mn = Mathf.Min(r, Mathf.Min(g, b));
                var d = mx - mn + 1e-9f;
                float hue;
                if (mx == r)
                    hue = Mathf.Repeat((g - b) / d, 6f) / 6f;
                else if (mx == g)
                    hue = ((b - r) / d + 2f) / 6f;
                else
                    hue = ((r - g) / d + 4f) / 6f;
                var sat = mx > 0f ? (mx - mn) / (mx + 1e-9f) : 0f;
                var dh = Mathf.Abs(hue - ColourHue);
                dh = Mathf.Min(dh, 1f - dh);
                mask[i] = dh <= ColourHueWidth && sat >= ColourSatMin && mx >= ColourValMin ? 1f : 0f;
            }
            return mask;
        }

        public void Dispose()
        {
            if (ownsRunner)
                runner?.Dispose();
        }
    }
}
