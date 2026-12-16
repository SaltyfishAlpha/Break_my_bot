using System;
using System.IO;
using System.Linq;
using Unity.InferenceEngine;
using UnityEngine;

namespace BMB
{
    /// <summary>
    /// Runs export/models/go2_rgb_ice.onnx (yaml rgb_ice): input "rgb" [1, 3, H, W] float in [0, 1] (RGB, row 0 at the top),
    /// output "probs" [1, 3, H / 4, W / 4] class probabilities (ground, visible ice, other). Models load from
    /// Resources/BMB/Models (BMB/Sync models). A side model: it never produces actions.
    /// </summary>
    public sealed class RgbIceRunner : IDisposable
    {
        public const string ModelName = "go2_rgb_ice";

        readonly Worker worker;
        readonly int width, height;

        public int OutHeight => height / 4;
        public int OutWidth => width / 4;

        public static RgbIceRunner Load(RobotInterface itf, BackendType backend = BackendType.CPU)
        {
            var asset = Resources.Load<ModelAsset>($"{PolicyRunner.ResourcesDir}/{ModelName}");
            if (asset == null)
                throw new FileNotFoundException($"Resources/{PolicyRunner.ResourcesDir}/{ModelName}.onnx not found; run BMB/Sync models");
            return new RgbIceRunner(asset, itf.RgbIce ?? throw new InvalidOperationException("robot_interface.yaml has no rgb_ice"), backend);
        }

        public RgbIceRunner(ModelAsset asset, RgbIceSpec spec, BackendType backend = BackendType.CPU)
        {
            width = spec.Camera.Width;
            height = spec.Camera.Height;
            var model = ModelLoader.Load(asset);
            if (model.inputs.Count != 1 || model.inputs[0].name != "rgb")
                throw new InvalidDataException($"{ModelName}: expected the single input \"rgb\", got [{string.Join(", ", model.inputs.Select(i => i.name))}]");
            if (model.outputs.Count != 1 || model.outputs[0].name != "probs")
                throw new InvalidDataException($"{ModelName}: expected the single output \"probs\"");
            worker = new Worker(model, backend);
        }

        /// <summary>
        /// <paramref name="rgbHwc"/> is the image [H, W, 3] uint8, row 0 at the top (the PNG / the reference); returns probs
        /// [3, H / 4, W / 4] row-major.
        /// </summary>
        public float[] Run(byte[] rgbHwc)
        {
            if (rgbHwc.Length != height * width * 3)
                throw new ArgumentException($"image has {rgbHwc.Length} bytes, expected {height}×{width}×3");
            var chw = new float[3 * height * width];
            for (var y = 0; y < height; y++)
                for (var x = 0; x < width; x++)
                    for (var c = 0; c < 3; c++)
                        chw[(c * height + y) * width + x] = rgbHwc[(y * width + x) * 3 + c] / 255f;
            using var input = new Tensor<float>(new TensorShape(1, 3, height, width), chw);
            worker.Schedule(input);
            using var output = (worker.PeekOutput("probs") as Tensor<float>).ReadbackAndClone();
            return output.DownloadToArray();
        }

        public void Dispose() => worker?.Dispose();
    }
}
