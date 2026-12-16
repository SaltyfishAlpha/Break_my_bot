using System;
using UnityEngine;

namespace BMB
{
    /// <summary>
    /// The ten-level ladder for the pilot experiments. Each level is meant to take a competent pilot about 30 simulated seconds, so
    /// the difficulty comes from what is on the way, not from a longer walk: terrain that is walkable but not flat (stairs, a hill, a
    /// rough patch), obstacles that must be avoided (ice, walls, pits), and the player's own disturbances scripted into the round
    /// (pushes, thrown balls, added payload, a tug on the body, the ground turning slippery). Levels 5 and up use hard mode (walls
    /// above 16 cm, pits deeper than 16 cm, pushes above 0.5 m/s, balls above 7.5 N·s, payload above 3 kg), i.e. beyond what the
    /// locomotion policy was trained for.
    ///
    /// Positions are metres along the way from the start to the goal; a seed jitters positions and sizes and mirrors the level.
    /// Every level has a route round its walls, pits and ice (checked for many seeds); the hills, stairs and rough patches may be walked over.
    ///
    /// <list type="table">
    /// <item><term>1 Open field</term><description>flat, one gentle push</description></item>
    /// <item><term>2 Steps</term><description>two 6 cm steps on the line, a push</description></item>
    /// <item><term>3 The hill</term><description>an 18° hill, a rough patch, a push on the slope</description></item>
    /// <item><term>4 Thin ice</term><description>an ice patch, a rough patch, a ball from the side</description></item>
    /// <item><term>5 Wall and pit</term><description>a 30 cm wall, a 25 cm pit, a hard push between them</description></item>
    /// <item><term>6 Slalom</term><description>three 40 cm walls that each leave one side open, rough ground between them, ice, a pit, a push at the middle gate, a payload, a ball</description></item>
    /// <item><term>7 Gauntlet+</term><description>ice, a wall, a pit, 12 cm stairs, a push, a payload dropped on the robot</description></item>
    /// <item><term>8 Icy slope</term><description>a hill with ice on its top, rough ground, a pit, a ball, a push</description></item>
    /// <item><term>9 The gate</term><description>ice, a 2 m gap between two walls, 13 cm stairs, a pit, a push, a ball and a tug on the body</description></item>
    /// <item><term>10 Everything</term><description>ice, two walls, a hill, a rough patch, a pit; the ground turns slippery, a 1 m/s push, a payload, a ball and a tug</description></item>
    /// </list>
    /// </summary>
    public static class VisionLevels
    {
        public const int Count = 10;

        public static readonly string[] Names =
        {
            "", "Open field", "Steps", "The hill", "Thin ice", "Wall and pit", "Slalom", "Gauntlet+", "Icy slope", "The gate", "Everything",
        };

        /// <summary>
        /// Which design each level is. The ladder is ordered by MEASURED difficulty (the reference planner's success over 5 seeds, and how far
        /// a blind straight walk gets), not by how much each design contains: the slalom looks complicated but the planner finds it easy.
        /// </summary>
        static readonly int[] Design = { 0, 1, 2, 3, 4, 5, 8, 6, 7, 9, 10 };

        static readonly float[] Distance = { 0f, 12f, 12f, 12f, 12f, 12.5f, 13.5f, 13f, 14f, 13.5f, 15.3f };

        /// <summary>Length of a stair block with this many steps (up, plateau, down; <see cref="GroundFeature"/>).</summary>
        public static float StairsLength(int steps) => 2f * steps * GroundFeature.StairDepth + GroundFeature.Plateau;

        /// <summary>Length of a hill with this rise and slope.</summary>
        public static float HillLength(float rise, float slopeDeg) => 2f * rise / Mathf.Tan(slopeDeg * Mathf.Deg2Rad) + GroundFeature.Plateau;

        public static bool IsHard(int level) => level >= 5;

        public static VisionLayout Make(int level, int seed)
        {
            if (level < 1 || level > Count)
                throw new ArgumentOutOfRangeException(nameof(level), "levels are 1-10");
            var rng = new System.Random(unchecked(seed * 7919 + level * 104729 + 12345));
            float U(float a, float b) => a + (float)rng.NextDouble() * (b - a);
            var mirror = rng.NextDouble() < 0.5 ? -1f : 1f;
            var L = new VisionLayout { Seed = seed, Level = level, Name = Names[level], HardMode = IsHard(level) };
            var design = Design[level];
            var distance = Distance[design] + U(-0.4f, 0.4f);
            L.Goal = new Vector2(distance, U(-0.8f, 0.8f) * mirror);
            var dir = L.Goal.normalized;
            var normal = new Vector2(-dir.y, dir.x);
            Vector2 At(float x, float offset) => dir * x + normal * offset * mirror;
            var hazards = L.Hazards;
            void Ice(float x, float o, float r) => hazards.Add(new VisionLayout.Hazard { Kind = VisionLayout.Kind.Ice, Centre = At(x, o), Radius = r, Mu = 0.05f });
            void Box(float x, float o, float width, float height) => hazards.Add(new VisionLayout.Hazard { Kind = VisionLayout.Kind.Box, Centre = At(x, o), Size = new Vector2(1.2f, width), Height = height });
            void Pit(float x, float o, float width, float length, float depth) => hazards.Add(new VisionLayout.Hazard { Kind = VisionLayout.Kind.Pit, Centre = At(x, o), Size = new Vector2(length, width), Height = depth });
            void Stairs(float x, float o, float width, int steps, float step) => hazards.Add(new VisionLayout.Hazard { Kind = VisionLayout.Kind.Stairs, Centre = At(x, o), Size = new Vector2(StairsLength(steps), width), Height = step, Steps = steps });
            void Hill(float x, float o, float width, float rise, float slope) => hazards.Add(new VisionLayout.Hazard { Kind = VisionLayout.Kind.Ramp, Centre = At(x, o), Size = new Vector2(HillLength(rise, slope), width), Height = rise, SlopeDeg = slope });
            void Rough(float x, float o, float width, float length, float height) => hazards.Add(new VisionLayout.Hazard { Kind = VisionLayout.Kind.Rough, Centre = At(x, o), Size = new Vector2(length, width), Height = height });

            var events = L.Events;
            float Side() => (rng.NextDouble() < 0.5 ? 1f : -1f);
            void Push(float x, float forward, float lateral) => events.Add(new VisionLayout.ScriptEvent { Kind = VisionLayout.EventKind.Push, At = x, Vec = new Vector2(forward, lateral * Side()) });
            void Ball(float t, float speed, float mass, float side) => events.Add(new VisionLayout.ScriptEvent { Kind = VisionLayout.EventKind.Ball, ByTime = true, At = t, Vec = new Vector2(speed, side * mirror), Value = mass });
            void Payload(float t, float kg) => events.Add(new VisionLayout.ScriptEvent { Kind = VisionLayout.EventKind.Payload, ByTime = true, At = t, Value = kg });
            void Friction(float x, float mu) => events.Add(new VisionLayout.ScriptEvent { Kind = VisionLayout.EventKind.Friction, At = x, Value = mu });
            void Tug(float x, float force, float seconds) => events.Add(new VisionLayout.ScriptEvent { Kind = VisionLayout.EventKind.Tug, At = x, Vec = new Vector2(0f, force * Side()), Seconds = seconds });

            switch (design)
            {
                case 1:
                    Push(6.0f, 0f, 0.3f);
                    break;
                case 2:
                    Stairs(4.0f + U(-0.3f, 0.3f), U(-0.3f, 0.3f), 3.4f, 2, 0.06f);
                    Push(8.6f, 0f, 0.4f);
                    break;
                case 3:
                    Hill(4.4f + U(-0.3f, 0.3f), U(-0.3f, 0.3f), 3.4f, 0.40f, 18f);
                    Rough(8.8f + U(-0.2f, 0.2f), U(-0.3f, 0.3f), 3.4f, 3.0f, 0.05f);
                    Push(5.0f, 0f, 0.5f);
                    break;
                case 4:
                    Ice(3.6f + U(-0.3f, 0.3f), U(-0.4f, 0.4f), U(1.1f, 1.3f));
                    Rough(7.6f + U(-0.2f, 0.2f), U(-0.3f, 0.3f), 3.4f, 3.0f, 0.06f);
                    Ball(9f, 2.5f, 0.4f, Side());
                    break;
                case 5:
                    Box(4.0f + U(-0.3f, 0.3f), U(-0.5f, 0.5f), 3.0f, 0.30f);
                    Pit(8.3f + U(-0.2f, 0.2f), U(-0.5f, 0.5f), 2.4f, 1.6f, 0.25f);
                    Push(6.2f, 0f, 0.7f);
                    break;
                case 6:
                    Ice(2.8f + U(-0.2f, 0.2f), U(-0.5f, 0.5f), U(1.0f, 1.2f));
                    Box(5.4f + U(-0.2f, 0.2f), U(-0.6f, 0.6f), U(2.4f, 3.0f), 0.35f);
                    Pit(8.0f + U(-0.2f, 0.2f), U(-0.6f, 0.6f), 2.0f, 1.4f, 0.30f);
                    Stairs(10.8f, U(-0.3f, 0.3f), 3.4f, 3, 0.12f);
                    Push(4.2f, 0f, 0.6f);
                    Payload(7f, 2.5f);
                    break;
                case 7:
                    Hill(4.6f + U(-0.2f, 0.2f), U(-0.2f, 0.2f), 3.6f, 0.45f, 20f);
                    Ice(4.6f + U(-0.2f, 0.2f), U(-0.4f, 0.4f), 0.8f);   // on the hill's top
                    Rough(8.8f + U(-0.2f, 0.2f), U(-0.3f, 0.3f), 3.4f, 2.8f, 0.06f);
                    Pit(10.8f, U(-0.5f, 0.5f), 2.0f, 1.4f, 0.25f);
                    Ball(8f, 2.5f, 0.5f, 1f);
                    Push(7.0f, 0f, 0.5f);
                    break;
                case 8:
                    Box(3.0f + U(-0.15f, 0.15f), 1.5f, 3.0f, 0.40f);
                    Box(5.9f + U(-0.15f, 0.15f), -1.5f, 3.0f, 0.40f);
                    Box(8.8f + U(-0.15f, 0.15f), 1.5f, 3.0f, 0.40f);
                    Rough(4.45f, 0f, 3.6f, 1.2f, 0.06f);    // between the walls
                    Rough(7.35f, 0f, 3.6f, 1.2f, 0.06f);
                    Ice(10.6f + U(-0.2f, 0.2f), U(-0.4f, 0.4f), 1.0f);
                    Pit(12.0f + U(-0.1f, 0.1f), U(-0.5f, 0.5f), 1.8f, 1.4f, 0.25f);
                    Payload(5f, 3f);
                    Push(5.9f, 0f, 1.0f);
                    Ball(14f, 3.5f, 1.0f, 1f);
                    break;
                case 9:
                {
                    var c = U(-0.5f, 0.5f);
                    Ice(2.6f, c + U(-0.3f, 0.3f), U(1.0f, 1.2f));
                    Box(6.0f, c + 2.5f, 3.0f, 0.40f);
                    Box(6.0f, c - 2.5f, 3.0f, 0.40f);
                    Stairs(8.6f, c, 3.4f, 3, 0.13f);
                    Pit(11.4f, c + U(-0.5f, 0.5f), 2.0f, 1.4f, 0.30f);
                    Push(4.0f, 0f, 0.6f);
                    Tug(7.4f, 70f, 0.9f);
                    Ball(10f, 3.5f, 0.8f, Side());
                    break;
                }
                case 10:
                    Ice(2.3f + U(-0.1f, 0.1f), U(-0.5f, 0.5f), U(0.9f, 1.1f));
                    Box(4.2f, U(-0.5f, 0.5f) + 1.4f, 3.0f, 0.35f);
                    Box(6.4f, -1.5f, 3.0f, 0.35f);
                    Hill(8.6f, U(-0.2f, 0.2f), 3.6f, 0.40f, 18f);
                    Rough(11.4f, U(-0.2f, 0.2f), 3.4f, 2.4f, 0.06f);
                    Pit(13.0f, U(-0.4f, 0.4f), 2.0f, 1.4f, 0.30f);
                    Payload(4f, 3f);
                    Push(5.0f, 0f, 1.0f);
                    Friction(7.0f, 0.6f);
                    Tug(10.4f, 120f, 0.8f);
                    Ball(15f, 4f, 1.0f, 1f);
                    break;
            }
            return L;
        }

        public static string Title(int level) => $"{level} · {Names[level]}";
    }
}
