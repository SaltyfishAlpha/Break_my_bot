using System;

namespace BMB
{
    /// <summary>
    /// The whole-level danger map of docs/unity_handoff.md §12.3: the terrain-risk model on a large height grid (H and W are
    /// dynamic), once per heading, the max over the headings. Grids are row-major [h, w] with x fastest, 0.1 m cells, x forward
    /// and y left in the grid's frame; output cell (i, j) is the risk of the input cell (i + 8, j + 8) for heading +x. Other
    /// headings rotate the grid by 90°. Compute it when the level loads or changes, not every frame.
    /// </summary>
    public static class LevelRiskMap
    {
        public const int Border = 8;   // (receptive_field − 1) / 2

        /// <summary>Rotates a square grid [n, n] by 90° counter-clockwise (x → y), k times (k may be negative).</summary>
        public static float[] Rotate(float[] g, int n, int k)
        {
            k = ((k % 4) + 4) % 4;
            var r = (float[])g.Clone();
            for (var t = 0; t < k; t++)
            {
                var next = new float[n * n];
                for (var y = 0; y < n; y++)
                    for (var x = 0; x < n; x++)
                        next[(n - 1 - x) * n + y] = r[y * n + x];   // (x, y) → (y, n − 1 − x)
                r = next;
            }
            return r;
        }

        /// <summary>
        /// Risk of falling within 25 steps (channel 0) with the base at each cell, max over <paramref name="headings"/> (1, 2 or 4
        /// quarter-turn headings). Returns [n − 16, n − 16]. <paramref name="ice"/> may be null.
        /// </summary>
        public static float[] Compute(TerrainRiskRunner runner, float[] height, float[] ice, int n, float[] cond, int headings = 4)
        {
            if (height.Length != n * n)
                throw new ArgumentException($"height has {height.Length} values, expected {n}×{n}");
            var m = n - 2 * Border;
            var best = new float[m * m];
            for (var k = 0; k < headings; k++)
            {
                var turns = k * (4 / headings);
                var risk = runner.Run(Rotate(height, n, turns), ice == null ? null : Rotate(ice, n, turns), n, n, cond);
                var channel0 = new float[m * m];
                Array.Copy(risk, 0, channel0, 0, m * m);
                var back = Rotate(channel0, m, -turns);
                for (var i = 0; i < best.Length; i++)
                    best[i] = Math.Max(best[i], back[i]);
            }
            return best;
        }
    }
}
