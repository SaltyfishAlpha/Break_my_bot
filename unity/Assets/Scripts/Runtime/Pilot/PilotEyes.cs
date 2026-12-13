using System;
using System.Collections.Generic;
using UnityEngine;

namespace BMB
{
    /// <summary>What the AI pilot sees: a JPEG of the robot's front camera.</summary>
    public interface IPilotEyes : IDisposable
    {
        byte[] CaptureJpeg();
    }

    /// <summary>
    /// The Go2's own front camera as the pilot's eyes: the URDF's <c>front_camera</c> link (0.33 m ahead of the base, about 0.4 m
    /// above the ground, looking straight ahead, 120° wide as the real 1280 × 720 camera), rendered at 640 × 360 (about 300 image
    /// tokens). The player's overlays (the ghost robot, the goal and path drawing, the brush, the risk heat map) are switched
    /// off for the shot: the pilot sees the world, not the interface.
    /// </summary>
    public sealed class RgbCameraEyes : IPilotEyes
    {
        public const int Width = 640, Height = 360, Quality = 80;

        readonly RgbCamera camera;
        readonly List<Renderer> overlays = new List<Renderer>();

        public RgbCameraEyes(Go2Controller controller)
        {
            camera = RgbCamera.Attach(controller.Body.transform, controller.Interface, Width, Height);
        }

        /// <summary>The player's overlays in the scene (ghost robot, goal and path drawing), to be switched off for a shot.</summary>
        public static void CollectOverlays(List<Renderer> into)
        {
            into.Clear();
            foreach (var g in UnityEngine.Object.FindObjectsByType<GhostRobot>(FindObjectsSortMode.None))
                into.AddRange(g.GetComponentsInChildren<Renderer>());
            foreach (var v in UnityEngine.Object.FindObjectsByType<PilotView>(FindObjectsSortMode.None))
                into.AddRange(v.GetComponentsInChildren<Renderer>());
            foreach (var v in UnityEngine.Object.FindObjectsByType<GhostView>(FindObjectsSortMode.None))
                into.AddRange(v.GetComponentsInChildren<Renderer>());
        }

        public byte[] CaptureJpeg()
        {
            CollectOverlays(overlays);
            return camera.CaptureJpeg(Quality, overlays);
        }

        public void Dispose()
        {
            if (camera != null)
                UnityEngine.Object.DestroyImmediate(camera.gameObject);
        }
    }
}
