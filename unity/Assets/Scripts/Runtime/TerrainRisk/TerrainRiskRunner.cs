using System;
using System.IO;
using System.Linq;
using Unity.InferenceEngine;
using UnityEngine;

namespace BMB
{
    /// <summary>
    /// Runs export/models/go2_terrain_risk.onnx (docs/unity_handoff.md §12): inputs "height" [1, 1, H, W], "ice"
    /// [1, 1, H, W] and "cond" [1, 5] = (vx, vy, wz, policy_v1, policy_v2); output "risk" [1, 2, H − 16, W − 16],
    /// P(fall within 25 / 50 steps) with the base at each cell, heading +x. H and W are dynamic (a window, or a whole
    /// level). Models load from Resources/BMB/Models (BMB/Sync models). It never produces actions.
    /// </summary>
    public sealed class TerrainRiskRunner : IDisposable
    {
        public const string ModelName = "go2_terrain_risk";

        readonly Worker worker;
        readonly TerrainRiskSpec spec;
        readonly string[] policies;

        public BackendType Backend { get; }

        public static TerrainRiskRunner Load(RobotInterface itf, BackendType backend = BackendType.CPU)
        {
            var asset = Resources.Load<ModelAsset>($"{PolicyRunner.ResourcesDir}/{ModelName}");
            if (asset == null)
                throw new FileNotFoundException($"Resources/{PolicyRunner.ResourcesDir}/{ModelName}.onnx not found; run BMB/Sync models");
            return new TerrainRiskRunner(asset, itf, backend);
        }

        public TerrainRiskRunner(ModelAsset asset, RobotInterface itf, BackendType backend = BackendType.CPU)
        {
            spec = itf.TerrainRisk ?? throw new InvalidOperationException("robot_interface.yaml has no terrain_risk");
            policies = itf.WorldModel?.Policies?.ToArray() ?? new[] { "v1", "v2" };
            Backend = backend;
            var model = ModelLoader.Load(asset);
            var inputs = model.inputs.Select(i => i.name).ToArray();
            if (!inputs.SequenceEqual(new[] { "height", "ice", "cond" }))
                throw new InvalidDataException($"{ModelName}: inputs [{string.Join(", ", inputs)}], expected [height, ice, cond]; run BMB/Sync models");
            if (model.outputs.Count != 1 || model.outputs[0].name != "risk")
                throw new InvalidDataException($"{ModelName}: expected the single output \"risk\"");
            worker = new Worker(model, backend);
        }

        /// <summary>
        /// cond = (vx, vy, wz, one-hot over world_model.policies). <paramref name="policy"/> is "v1" or "v2".
        /// </summary>
        public float[] Cond(Vector3 command, string policy)
        {
            var c = new float[3 + policies.Length];
            c[0] = command.x; c[1] = command.y; c[2] = command.z;
            var k = Array.IndexOf(policies, policy);
            if (k < 0)
                throw new ArgumentException($"unknown policy {policy}");
            c[3 + k] = 1f;
            return c;
        }

        /// <summary>
        /// One run. <paramref name="height"/> and <paramref name="ice"/> are [h × w] row-major (x fastest, as the
        /// yaml's window); <paramref name="ice"/> may be null (all zeros). Returns risk [2, h − 16, w − 16] row-major.
        /// </summary>
        public float[] Run(float[] height, float[] ice, int h, int w, float[] cond)
        {
            if (height.Length != h * w)
                throw new ArgumentException($"height has {height.Length} values, expected {h}×{w}");
            if (ice != null && ice.Length != h * w)
                throw new ArgumentException($"ice has {ice.Length} values, expected {h}×{w}");
            using var tHeight = new Tensor<float>(new TensorShape(1, 1, h, w), Centre(height));
            using var tIce = new Tensor<float>(new TensorShape(1, 1, h, w), ice ?? new float[h * w]);
            using var tCond = new Tensor<float>(new TensorShape(1, cond.Length), cond);
            worker.SetInput("height", tHeight);
            worker.SetInput("ice", tIce);
            worker.SetInput("cond", tCond);
            worker.Schedule();
            using var output = (worker.PeekOutput("risk") as Tensor<float>).ReadbackAndClone();
            return output.DownloadToArray();
        }

        /// <summary>
        /// The model is exactly invariant to a constant height offset; subtracting the centre first keeps float32 precision
        /// (§12.1). Returns the input itself if the centre is already 0 (no copy).
        /// </summary>
        static float[] Centre(float[] height)
        {
            var c = height[height.Length / 2];
            if (c == 0f)
                return height;
            var r = new float[height.Length];
            for (var k = 0; k < r.Length; k++)
                r[k] = height[k] - c;
            return r;
        }

        public void Dispose() => worker?.Dispose();
    }
}
