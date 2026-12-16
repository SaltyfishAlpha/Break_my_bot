using System;
using System.Collections.Generic;

namespace BMB
{
    /// <summary>
    /// Camera probabilities → terrain_risk's ice channel (docs/unity_handoff.md §14.6), the C# port of
    /// models/rgb_ice/camera.py and project.py. Everything is in the Isaac frame (x forward, y left, z up) and float64, so
    /// it agrees with the Python reference at cell borders. Rotations are row-major 3×3 (body → world).
    /// </summary>
    public sealed class RgbIceProjection
    {
        public int Width { get; }
        public int Height { get; }
        public double F { get; }
        public double Near { get; }
        readonly double[] mountXyz;
        readonly double[] mountR;

        public RgbIceProjection(RgbCameraSpec c)
        {
            Width = c.Width;
            Height = c.Height;
            Near = c.NearM;
            F = Width / 2.0 / Math.Tan(c.HfovDeg * Math.PI / 180.0 / 2.0);
            mountXyz = new double[] { c.MountXyz[0], c.MountXyz[1], c.MountXyz[2] };
            mountR = RpyToMatrix(c.MountRpy[0], c.MountRpy[1], c.MountRpy[2]);
        }

        /// <summary>URDF / ZYX convention: R = Rz(yaw) Ry(pitch) Rx(roll).</summary>
        public static double[] RpyToMatrix(double roll, double pitch, double yaw)
        {
            double cr = Math.Cos(roll), sr = Math.Sin(roll), cp = Math.Cos(pitch), sp = Math.Sin(pitch), cy = Math.Cos(yaw), sy = Math.Sin(yaw);
            return new[]
            {
                cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
                sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
                -sp, cp * sr, cp * cr,
            };
        }

        /// <summary>(w, x, y, z) → rotation matrix (body → world); the quaternion is normalised first.</summary>
        public static double[] QuatToMatrix(double w, double x, double y, double z)
        {
            var n = Math.Sqrt(w * w + x * x + y * y + z * z);
            w /= n; x /= n; y /= n; z /= n;
            return new[]
            {
                1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
            };
        }

        static double[] Mul(double[] a, double[] b)
        {
            var r = new double[9];
            for (var i = 0; i < 3; i++)
                for (var j = 0; j < 3; j++)
                    r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
            return r;
        }

        /// <summary>Camera position and rotation (camera → world) from the base pose.</summary>
        public void CameraPose(double[] basePos, double[] baseR, out double[] camPos, out double[] camR)
        {
            camPos = new double[3];
            for (var i = 0; i < 3; i++)
                camPos[i] = basePos[i] + baseR[i * 3] * mountXyz[0] + baseR[i * 3 + 1] * mountXyz[1] + baseR[i * 3 + 2] * mountXyz[2];
            camR = Mul(baseR, mountR);
        }

        /// <summary>
        /// The window points (world, Isaac frame) of terrain_risk.window for a base at (x, y) with yaw: point (i, j) is at
        /// (x0 + res·i, y0 + res·j) in the yaw frame, with the ray-cast height. Returns [ny · nx · 3], x fastest.
        /// </summary>
        public static double[] WindowPoints(double x, double y, double yaw, float[] heights, int nx, int ny, double x0, double y0, double res)
        {
            var pts = new double[ny * nx * 3];
            double c = Math.Cos(yaw), s = Math.Sin(yaw);
            for (var j = 0; j < ny; j++)
                for (var i = 0; i < nx; i++)
                {
                    // float32 grid like the Python reference (torch.float32 grid_xy), then widened
                    var lx = (float)(x0 + res * i);
                    var ly = (float)(y0 + res * j);
                    var k = (j * nx + i) * 3;
                    pts[k] = x + c * lx - s * ly;
                    pts[k + 1] = y + s * lx + c * ly;
                    pts[k + 2] = heights[j * nx + i];
                }
            return pts;
        }

        /// <summary>World point → image coordinates u, v, depth X along the optical axis and range (distance). u, v are NaN behind the camera.</summary>
        public void Project(double[] camPos, double[] camR, double px, double py, double pz, out double u, out double v, out double depth, out double range)
        {
            double dx = px - camPos[0], dy = py - camPos[1], dz = pz - camPos[2];
            // world → camera: R^T d
            var X = camR[0] * dx + camR[3] * dy + camR[6] * dz;
            var Y = camR[1] * dx + camR[4] * dy + camR[7] * dz;
            var Z = camR[2] * dx + camR[5] * dy + camR[8] * dz;
            if (X > 1e-9)
            {
                u = Width / 2.0 - F * Y / X;
                v = Height / 2.0 - F * Z / X;
            }
            else
                u = v = double.NaN;
            depth = X;
            range = Math.Sqrt(dx * dx + dy * dy + dz * dz);
        }

        public bool InView(double u, double v, double depth) =>
            depth > Near && !double.IsNaN(u) && u >= 0 && u < Width && v >= 0 && v < Height;

        /// <summary>
        /// Bilinear read of a map [h, w] covering the image at image point (u, v); map cell (a, b) is centred at image point
        /// ((b + .5) · width / w, (a + .5) · height / h). Clamped at the borders.
        /// </summary>
        public double SampleMap(float[] map, int h, int w, double u, double v)
        {
            var x = Math.Min(Math.Max(u * (w / (double)Width) - 0.5, 0), w - 1);
            var y = Math.Min(Math.Max(v * (h / (double)Height) - 0.5, 0), h - 1);
            int x0 = (int)Math.Floor(x), y0 = (int)Math.Floor(y);
            int x1 = Math.Min(x0 + 1, w - 1), y1 = Math.Min(y0 + 1, h - 1);
            double fx = x - x0, fy = y - y0;
            return map[y0 * w + x0] * (1 - fx) * (1 - fy) + map[y0 * w + x1] * fx * (1 - fy)
                 + map[y1 * w + x0] * (1 - fx) * fy + map[y1 * w + x1] * fx * fy;
        }

        /// <summary>
        /// P(visible ice), range and observed for every window point. A point is observed if it is in front of the camera,
        /// inside the image and not <paramref name="occluded"/> (the ray test, may be null); p is NaN where not observed.
        /// <paramref name="probIce"/> is the model's class-1 map [h, w].
        /// </summary>
        public void Observe(double[] camPos, double[] camR, double[] pts, float[] probIce, int h, int w, bool[] occluded,
                            double[] p, double[] range, bool[] seen)
        {
            var n = pts.Length / 3;
            for (var k = 0; k < n; k++)
            {
                Project(camPos, camR, pts[3 * k], pts[3 * k + 1], pts[3 * k + 2], out var u, out var v, out var depth, out var r);
                range[k] = r;
                seen[k] = InView(u, v, depth) && (occluded == null || !occluded[k]);
                p[k] = seen[k] ? SampleMap(probIce, h, w, u, v) : double.NaN;
            }
        }
    }

    /// <summary>
    /// World-fixed memory of P(visible ice) per res × res cell (yaml rgb_ice.memory; port of project.py IceMemory). A cell keeps
    /// the P of its closest observation; a new one replaces it if its range is ≤ the stored range or the stored one is older
    /// than max_age_s. Points are processed in window order (row j, then x fastest), so ties are deterministic. Reset with the episode.
    /// </summary>
    public sealed class IceMemoryMap
    {
        readonly double res, maxAge;
        readonly Dictionary<(long, long), (double p, double range, double t)> cells = new Dictionary<(long, long), (double, double, double)>();

        public IceMemoryMap(RgbMemorySpec spec) : this(spec.Res, spec.MaxAgeS) { }
        public IceMemoryMap(double res, double maxAgeS) { this.res = res; maxAge = maxAgeS; }

        public int Count => cells.Count;
        public void Reset() => cells.Clear();

        // numpy's np.round and Math.Round both round half to even
        (long, long) Key(double x, double y) => ((long)Math.Round(x / res), (long)Math.Round(y / res));

        public void Update(double[] pts, double[] p, double[] range, bool[] seen, double t)
        {
            for (var k = 0; k < seen.Length; k++)
            {
                if (!seen[k])
                    continue;
                var key = Key(pts[3 * k], pts[3 * k + 1]);
                if (!cells.TryGetValue(key, out var old) || range[k] <= old.range || t - old.t > maxAge)
                    cells[key] = (p[k], range[k], t);
            }
        }

        /// <summary>Remembered P at a point (NaN where never observed).</summary>
        public double Read(double x, double y) => cells.TryGetValue(Key(x, y), out var c) ? c.p : double.NaN;

        /// <summary>1.0 where the remembered P exceeds the threshold, else 0.0 (never observed = 0, as hidden ice).</summary>
        public float IceChannel(double x, double y, double threshold)
        {
            var p = Read(x, y);
            return !double.IsNaN(p) && p > threshold ? 1f : 0f;
        }
    }
}
