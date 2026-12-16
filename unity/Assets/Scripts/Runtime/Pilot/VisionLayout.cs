using System;
using System.Collections.Generic;
using UnityEngine;

namespace BMB
{
    /// <summary>
    /// The "Gauntlet" of the MAP-vs-CAMERA experiment: a goal 9-11 m ahead and three hazards on the way, seeded, so every condition
    /// plays the same levels. All coordinates are local to the robot's start pose (x forward, y left, metres), so the level does
    /// not depend on where or how the robot spawns.
    ///
    /// <list type="number">
    /// <item><b>Ice</b> (visible, μ 0.05, radius 0.9-1.2 m) at about 34 % of the way, on the straight line.</item>
    /// <item><b>Box</b> (1.2 m long, 2-3 m wide across the path, 0.30-0.45 m high) at about 54 %: a wall the robot cannot climb.</item>
    /// <item><b>Pit</b> (1.4 × 1.6 m, 0.4 m deep, open and visible) at about 78 %.</item>
    /// </list>
    /// Each sits within a few tenths of a metre of the straight line, so walking straight at the goal meets all three; there is always a
    /// way round (nothing is wider than 3 m). The layout may be mirrored left-right by the seed. There are no hidden traps: both
    /// conditions can in principle see everything (the map lists it, the camera shows it).
    /// </summary>
    public sealed class VisionLayout
    {
        public enum Kind
        {
            /// <summary>Visible low-friction patch (disc).</summary>
            Ice,
            /// <summary>Raised block (a wall to go round when it is tall).</summary>
            Box,
            /// <summary>Open hole.</summary>
            Pit,
            /// <summary>Stairs up, plateau, stairs down: passable, a walk over rough footing.</summary>
            Stairs,
            /// <summary>A hill (ramp up, plateau, ramp down): passable.</summary>
            Ramp,
            /// <summary>A rough patch: passable.</summary>
            Rough,
        }

        /// <summary>What the player does to the robot during a round, scripted: a trigger (time into the round, or progress towards the goal) and an action.</summary>
        public enum EventKind { Push, Ball, Payload, Friction, Tug }

        public sealed class ScriptEvent
        {
            public EventKind Kind;
            /// <summary>True: <see cref="At"/> is seconds into the round (simulated); false: metres of progress along the way to the goal.</summary>
            public bool ByTime;
            public float At;
            /// <summary>Push: Δv (m/s) in the start frame (x forward, y left). Ball: y = side (+1 left, −1 right), x = speed (m/s). Tug: force (N) in the start frame.</summary>
            public Vector2 Vec;
            /// <summary>Ball mass (kg), payload (kg added), friction μ of the whole ground.</summary>
            public float Value;
            /// <summary>Tug duration (s).</summary>
            public float Seconds;

            public override string ToString()
            {
                var when = ByTime ? $"t = {At:0} s" : $"at {At:0.0} m";
                return Kind switch
                {
                    EventKind.Push => $"push ({Vec.x:0.0}, {Vec.y:0.0}) m/s {when}",
                    EventKind.Ball => $"ball {Value:0.0} kg at {Vec.x:0.0} m/s from the {(Vec.y >= 0 ? "left" : "right")} {when}",
                    EventKind.Payload => $"payload {Value:+0.0;-0.0} kg {when}",
                    EventKind.Friction => $"ground μ {Value:0.00} {when}",
                    _ => $"tug ({Vec.x:0}, {Vec.y:0}) N for {Seconds:0.0} s {when}",
                };
            }
        }

        public sealed class Hazard
        {
            public Kind Kind;
            /// <summary>Centre in the start frame (x forward, y left).</summary>
            public Vector2 Centre;
            /// <summary>Extent along local x and y (box, pit); ice uses <see cref="Radius"/>.</summary>
            public Vector2 Size;
            public float Radius;
            /// <summary>Box height, pit depth, step height or hill rise (m); rough: the noise height.</summary>
            public float Height;
            public float Mu;
            public int Steps;
            public float SlopeDeg;

            /// <summary>Terrain the robot is meant to walk over: it does not block the route.</summary>
            public bool Passable => Kind is Kind.Stairs or Kind.Ramp or Kind.Rough;

            public override string ToString() => Kind switch
            {
                Kind.Ice => $"ice μ {Mu:0.00} r {Radius:0.0} at ({Centre.x:0.0}, {Centre.y:0.0})",
                Kind.Stairs => $"stairs {Steps}×{Height * 100:0} cm, {Size.y:0.0} m wide at ({Centre.x:0.0}, {Centre.y:0.0})",
                Kind.Ramp => $"hill {SlopeDeg:0}°, rise {Height * 100:0} cm, {Size.y:0.0} m wide at ({Centre.x:0.0}, {Centre.y:0.0})",
                _ => $"{Kind.ToString().ToLowerInvariant()} {Size.x:0.0}×{Size.y:0.0} m, {Height * 100:0} cm at ({Centre.x:0.0}, {Centre.y:0.0})",
            };
        }

        public int Seed;
        /// <summary>1-10 for the ladder (<see cref="VisionLevels"/>), 0 for the plain Gauntlet of <see cref="Make"/>.</summary>
        public int Level;
        public string Name = "";
        public Vector2 Goal;
        public readonly List<Hazard> Hazards = new List<Hazard>();
        public readonly List<ScriptEvent> Events = new List<ScriptEvent>();
        /// <summary>The disturbance limits this level needs: true = hard mode (obstacles above 16 cm, pushes above 0.5 m/s, balls above 7.5 N·s ...).</summary>
        public bool HardMode;

        public static VisionLayout Make(int seed)
        {
            var rng = new System.Random(unchecked(seed * 7919 + 12345));
            float U(float a, float b) => a + (float)rng.NextDouble() * (b - a);
            var mirror = rng.NextDouble() < 0.5 ? -1f : 1f;
            var L = new VisionLayout { Seed = seed };
            var distance = U(9f, 11f);
            var lateral = U(-1.2f, 1.2f) * mirror;
            L.Goal = new Vector2(distance, lateral);
            Vector2 At(float f, float offset)
            {
                var dir = L.Goal.normalized;
                var normal = new Vector2(-dir.y, dir.x);
                return L.Goal * f + normal * offset * mirror;
            }
            L.Hazards.Add(new Hazard { Kind = Kind.Ice, Centre = At(U(0.30f, 0.38f), U(-0.5f, 0.5f)), Radius = U(0.9f, 1.2f), Mu = 0.05f });
            L.Hazards.Add(new Hazard { Kind = Kind.Box, Centre = At(U(0.50f, 0.58f), U(-0.6f, 0.6f)), Size = new Vector2(1.2f, U(2f, 3f)), Height = U(0.30f, 0.45f) });
            L.Hazards.Add(new Hazard { Kind = Kind.Pit, Centre = At(U(0.74f, 0.82f), U(-0.8f, 0.8f)), Size = new Vector2(1.4f, 1.6f), Height = 0.4f });
            return L;
        }

        /// <summary>True if the point is inside a hazard grown by <paramref name="margin"/> metres.</summary>
        public bool Blocked(Vector2 p, float margin)
        {
            foreach (var h in Hazards)
            {
                if (h.Passable)
                    continue;
                if (h.Kind == Kind.Ice)
                {
                    if ((p - h.Centre).magnitude <= h.Radius + margin)
                        return true;
                }
                else if (Mathf.Abs(p.x - h.Centre.x) <= h.Size.x / 2f + margin && Mathf.Abs(p.y - h.Centre.y) <= h.Size.y / 2f + margin)
                    return true;
            }
            return false;
        }

        public string Describe()
        {
            var sb = new System.Text.StringBuilder($"{(Level > 0 ? $"level {Level} ({Name}), " : "")}seed {Seed}: goal ({Goal.x:0.0}, {Goal.y:0.0})");
            foreach (var h in Hazards)
                sb.Append("; ").Append(h);
            foreach (var e in Events)
                sb.Append("; ").Append(e);
            return sb.ToString();
        }

        // --- placing it -----------------------------------------------------------------------------------------

        /// <summary>
        /// Clears the level and builds this layout in front of a robot at <paramref name="origin"/> (Unity) heading
        /// <paramref name="forward"/> (horizontal, Unity). The same calls the player's tools make.
        /// </summary>
        public void Apply(DisturbanceManager manager, Vector3 origin, Vector3 forward)
        {
            forward = Vector3.ProjectOnPlane(forward, Vector3.up).normalized;
            var left = -Vector3.Cross(Vector3.up, forward);
            var yaw = Mathf.Atan2(forward.x, forward.z) * Mathf.Rad2Deg;   // Unity yaw: from +z towards +x
            manager.ClearObstacles();
            manager.ClearFriction();
            foreach (var h in Hazards)
            {
                var world = origin + forward * h.Centre.x + left * h.Centre.y;
                world.y = 0f;
                if (h.Kind == Kind.Ice)
                    manager.PaintFriction(world, h.Radius, h.Mu);
                else
                    manager.PlaceObstacle(new GroundFeature
                    {
                        type = h.Kind switch
                        {
                            Kind.Box => GroundFeatureType.Box,
                            Kind.Pit => GroundFeatureType.Pit,
                            Kind.Stairs => GroundFeatureType.Stairs,
                            Kind.Ramp => GroundFeatureType.Ramp,
                            _ => GroundFeatureType.Rough,
                        },
                        // size: x = width (across the feature's forward), y = length along it (stairs and hills get their natural length);
                        // the feature's forward is the robot's
                        size = new Vector2(h.Size.y, h.Size.x),
                        yawDeg = yaw,
                        height = h.Height,
                        steps = h.Kind == Kind.Stairs ? Mathf.Max(1, h.Steps) : 3,
                        slopeDeg = h.Kind == Kind.Ramp ? h.SlopeDeg : 15f,
                        seed = Seed * 31 + 7,
                    }, world);
            }
        }

        /// <summary>The goal in the Isaac world frame for a robot at <paramref name="originIsaac"/> heading <paramref name="yawRad"/>.</summary>
        public Vector2 GoalWorld(Vector2 originIsaac, float yawRad) => originIsaac + Rotate(Goal, yawRad);

        public static Vector2 Rotate(Vector2 v, float a) => new Vector2(v.x * Mathf.Cos(a) - v.y * Mathf.Sin(a), v.x * Mathf.Sin(a) + v.y * Mathf.Cos(a));

        // --- a route round it (the reference planner) --------------------------------------------------------------

        /// <summary>
        /// A path from the start to the goal that keeps <paramref name="margin"/> metres from every hazard, in the start frame:
        /// dynamic programming over the lateral offset at stations every 0.25 m, minimising the sideways travel. Null if none exists.
        /// </summary>
        public List<Vector2> PlanRoute(float margin = 0.7f)
        {
            const float Step = 0.25f, LatStep = 0.25f, LatMax = 5f;
            var stations = Mathf.CeilToInt(Goal.x / Step);
            var lanes = Mathf.RoundToInt(2f * LatMax / LatStep) + 1;
            float Lat(int j) => -LatMax + j * LatStep;
            var cost = new float[stations + 1, lanes];
            var from = new int[stations + 1, lanes];
            for (var s = 0; s <= stations; s++)
                for (var j = 0; j < lanes; j++)
                    cost[s, j] = float.PositiveInfinity;
            var start = Mathf.RoundToInt((0f + LatMax) / LatStep);
            cost[0, start] = 0f;
            for (var s = 1; s <= stations; s++)
            {
                var x = Mathf.Min(s * Step, Goal.x);
                for (var j = 0; j < lanes; j++)
                {
                    if (Blocked(new Vector2(x, Lat(j)), margin) && s != stations)
                        continue;
                    for (var k = Mathf.Max(0, j - 2); k <= Mathf.Min(lanes - 1, j + 2); k++)   // at most 0.5 m sideways per 0.25 m station (a 63° slope: the robot turns on the spot)
                    {
                        if (float.IsPositiveInfinity(cost[s - 1, k]))
                            continue;
                        var c = cost[s - 1, k] + Mathf.Abs(Lat(j) - Lat(k)) + 0.01f * Mathf.Abs(Lat(j));
                        if (c < cost[s, j])
                        {
                            cost[s, j] = c;
                            from[s, j] = k;
                        }
                    }
                }
            }
            // the last station is the goal's x: end on the cheapest lane near the goal's y (the final leg to the goal itself is short)
            var end = -1;
            var best = float.PositiveInfinity;
            for (var j = 0; j < lanes; j++)
            {
                var c = cost[stations, j] + 2f * Mathf.Abs(Lat(j) - Goal.y);
                if (c < best)
                {
                    best = c;
                    end = j;
                }
            }
            if (end < 0 || float.IsPositiveInfinity(best))
                return null;
            var lane = new int[stations + 1];
            lane[stations] = end;
            for (var s = stations; s > 0; s--)
                lane[s - 1] = from[s, lane[s]];
            var path = new List<Vector2>();
            for (var s = 1; s <= stations; s++)
                path.Add(new Vector2(Mathf.Min(s * Step, Goal.x), Lat(lane[s])));
            path[path.Count - 1] = Goal;
            return path;
        }

        /// <summary>Every <paramref name="every"/>-th point of the path, and always the last: the waypoints the reference planner walks to.</summary>
        public static List<Vector2> Waypoints(List<Vector2> path, int every = 4)
        {
            var result = new List<Vector2>();
            for (var i = every - 1; i < path.Count; i += every)
                result.Add(path[i]);
            if (result.Count == 0 || result[result.Count - 1] != path[path.Count - 1])
                result.Add(path[path.Count - 1]);
            return result;
        }
    }
}
