using System.Collections.Generic;
using System.Linq;
using BMB.Editor;
using NUnit.Framework;
using UnityEngine;

namespace BMB.Tests
{
    /// <summary>The MAP-vs-CAMERA level and its bookkeeping: seeded, fair, solvable, and placed where it says.</summary>
    public class VisionExperimentTests
    {
        HeadlessWorld world;

        [TearDown]
        public void TearDown() => world?.Dispose();

        [Test]
        public void Layouts_are_seeded_with_goal_and_three_hazards_on_the_way()
        {
            var a = VisionLayout.Make(5);
            var b = VisionLayout.Make(5);
            Assert.AreEqual(a.Describe(), b.Describe());
            Assert.AreNotEqual(a.Describe(), VisionLayout.Make(6).Describe());
            for (var seed = 1; seed <= 60; seed++)
            {
                var l = VisionLayout.Make(seed);
                Assert.That(l.Goal.x, Is.InRange(9f, 11f));
                CollectionAssert.AreEqual(new[] { VisionLayout.Kind.Ice, VisionLayout.Kind.Box, VisionLayout.Kind.Pit }, l.Hazards.Select(h => h.Kind));
                foreach (var h in l.Hazards)
                {
                    Assert.Greater(h.Centre.magnitude, 2.1f, $"seed {seed}: {h} too close to the start");
                    Assert.Greater((h.Centre - l.Goal).magnitude, 1.5f, $"seed {seed}: {h} too close to the goal");
                }
                Assert.IsFalse(l.Blocked(Vector2.zero, 0.7f), "the start is free");
                Assert.IsFalse(l.Blocked(l.Goal, 0.7f), "the goal is free");
            }
        }

        [Test]
        public void The_straight_line_meets_the_hazards_and_there_is_always_a_way_round()
        {
            var meets = 0;
            for (var seed = 1; seed <= 60; seed++)
            {
                var l = VisionLayout.Make(seed);
                var blocked = Enumerable.Range(0, 200).Select(i => l.Goal * (i / 199f)).Count(p => l.Blocked(p, 0.3f));
                if (blocked > 0)
                    meets++;
                var route = l.PlanRoute();
                Assert.NotNull(route, $"seed {seed}: no route");
                Assert.AreEqual(l.Goal.x, route.Last().x, 1e-3f);
                foreach (var p in route.Take(route.Count - 1))
                    Assert.IsFalse(l.Blocked(p, 0.6f), $"seed {seed}: the route enters a hazard at {p}");
            }
            Assert.GreaterOrEqual(meets, 55, "the level is meant to be in the way of a straight walk");
        }

        [Test]
        public void Apply_places_the_ice_the_box_and_the_pit_where_the_layout_says_whatever_the_robots_heading()
        {
            world = HeadlessWorld.Create(flatGround: false);
            var level = world.AddLevelGround(new Vector2(40f, 40f));
            var robot = world.AddRobot("v2", Vector3.zero, worldModel: true);
            var manager = world.AddDisturbances(robot, level: level);
            world.Run(0.3f);
            var layout = VisionLayout.Make(3);
            // the robot faces Unity +x (a quarter turn from the default): everything must turn with it
            var forward = new Vector3(1f, 0f, 0f);
            layout.Apply(manager, Vector3.zero, forward);
            var left = -Vector3.Cross(Vector3.up, forward);
            foreach (var h in layout.Hazards)
            {
                var world3 = forward * h.Centre.x + left * h.Centre.y;
                if (h.Kind == VisionLayout.Kind.Ice)
                {
                    Assert.Less(robot.Zones.MuAt(world3), 0.2f, $"ice at {h}");
                    Assert.AreEqual(1f, robot.Zones.MuAt(forward * 0.5f), 1e-3f, "the start is not ice");
                }
                else
                {
                    var f = level.FeatureAt(world3);
                    Assert.NotNull(f, $"{h}");
                    Assert.AreEqual(h.Kind == VisionLayout.Kind.Box ? GroundFeatureType.Box : GroundFeatureType.Pit, f.type);
                }
            }
            layout.Apply(manager, Vector3.zero, Vector3.forward);   // re-applying clears the previous layout
            Assert.AreEqual(2, level.Features.Count);
        }

        [Test]
        public void Wilson_interval_and_summary()
        {
            var (lo, hi) = VisionExperiment.Wilson(8, 16);
            Assert.AreEqual(0.28, lo, 0.02);
            Assert.AreEqual(0.72, hi, 0.02);
            Assert.AreEqual(0.0, VisionExperiment.Wilson(0, 10).lo, 1e-9);
            Assert.AreEqual(1.0, VisionExperiment.Wilson(10, 10).hi, 1e-9);

            var records = new List<VisionExperiment.RunRecord>
            {
                new VisionExperiment.RunRecord { condition = "A", pilot = "llm", model = "m", effort = "low", layout = 1, success = true, score = 100, sim_time_s = 20, outcome = "reached", model_calls = 5 },
                new VisionExperiment.RunRecord { condition = "A", pilot = "llm", model = "m", effort = "low", layout = 2, success = false, score = 40, falls = 1, outcome = "timeout", model_calls = 9 },
                new VisionExperiment.RunRecord { condition = "B", pilot = "straight", layout = 1, success = false, score = 30, outcome = "cancelled" },
            };
            var text = VisionExperiment.Summarize(records, new VisionExperiment.Options { Layouts = 2, Reps = 1, TimeLimit = 90 });
            StringAssert.Contains("| A | 2 | 1/2 = 50 %", text);
            StringAssert.Contains("| B | 1 | 0/1 = 0 %", text);
            StringAssert.Contains("Model use", text);
            StringAssert.Contains("| 1 | 1/1 | 0/1 |", text);
        }

        // --- the ladder ------------------------------------------------------------------------------------------

        [Test]
        public void Every_level_of_the_ladder_is_solvable_for_every_seed_and_keeps_clear_of_start_and_goal()
        {
            for (var level = 1; level <= VisionLevels.Count; level++)
                for (var seed = 1; seed <= 60; seed++)
                {
                    var l = VisionLevels.Make(level, seed);
                    Assert.AreEqual(level, l.Level);
                    Assert.AreEqual(VisionLevels.Names[level], l.Name);
                    foreach (var h in l.Hazards)
                    {
                        var extent = h.Kind == VisionLayout.Kind.Ice ? h.Radius : Mathf.Max(h.Size.x, h.Size.y) / 2f;
                        Assert.Greater(h.Centre.magnitude - extent, 0.9f, $"level {level} seed {seed}: {h} too close to the start");
                        Assert.Greater((h.Centre - l.Goal).magnitude, 1.5f, $"level {level} seed {seed}: {h} too close to the goal");
                    }
                    Assert.IsFalse(l.Blocked(Vector2.zero, 0.6f), $"level {level} seed {seed}: the start is blocked");
                    Assert.IsFalse(l.Blocked(l.Goal, 0.6f), $"level {level} seed {seed}: the goal is blocked");
                    Assert.NotNull(l.PlanRoute(0.6f), $"level {level} seed {seed}: no route");
                }
        }

        [Test]
        public void The_ladder_adds_hazards_and_disturbances_while_every_level_stays_about_30_seconds_long()
        {
            var load = new int[VisionLevels.Count + 1];
            const int Seeds = 30;
            for (var level = 1; level <= VisionLevels.Count; level++)
            {
                var pathAverage = 0f;
                var goalAverage = 0f;
                for (var seed = 1; seed <= Seeds; seed++)
                {
                    var l = VisionLevels.Make(level, seed);
                    load[level] += l.Hazards.Count + l.Events.Count;
                    goalAverage += l.Goal.magnitude / Seeds;
                    var route = l.PlanRoute(0.6f);
                    var length = 0f;
                    var prev = Vector2.zero;
                    foreach (var p in route)
                    {
                        length += (p - prev).magnitude;
                        prev = p;
                    }
                    pathAverage += length / Seeds;
                }
                // a competent pilot walks about 0.6 m/s: 11-20 m of route is 20-35 s
                Assert.That(goalAverage, Is.InRange(11.5f, 16.5f), $"level {level}: goal distance");
                Assert.That(pathAverage, Is.InRange(11.5f, 21f), $"level {level}: route length");
            }
            Assert.AreEqual(1, load[1] / Seeds, "level 1: no hazard, one gentle push");
            // a count of things going on is only a rough guide (the measured difficulty is the success curve in experiments/claude_pilot/vision):
            // the first half is plainly lighter than the second, and the first and last levels are the lightest and the heaviest
            var firstHalfMax = 0;
            var secondHalfMin = int.MaxValue;
            for (var level = 1; level <= 5; level++)
                firstHalfMax = Mathf.Max(firstHalfMax, load[level]);
            for (var level = 6; level <= 10; level++)
                secondHalfMin = Mathf.Min(secondHalfMin, load[level]);
            Assert.Greater(secondHalfMin, firstHalfMax, "levels 6-10 carry more than levels 1-5");
            Assert.AreEqual(load.Skip(1).Min(), load[1]);
            Assert.AreEqual(load.Skip(1).Max(), load[VisionLevels.Count]);
            Assert.GreaterOrEqual(load[VisionLevels.Count], 9 * Seeds, "the last level has at least nine things going on");
        }

        [Test]
        public void Every_level_stays_inside_the_limits_of_the_mode_it_uses_so_nothing_is_clamped_silently()
        {
            var limits = DisturbanceLimits.CreateDefault();
            for (var level = 1; level <= VisionLevels.Count; level++)
                for (var seed = 1; seed <= 20; seed++)
                {
                    var l = VisionLevels.Make(level, seed);
                    Assert.AreEqual(level >= 5, l.HardMode, $"level {level}: hard mode from level 5");
                    var set = l.HardMode ? limits.hard : limits.training;
                    foreach (var h in l.Hazards)
                    {
                        if (h.Kind == VisionLayout.Kind.Box || h.Kind == VisionLayout.Kind.Pit)
                            Assert.LessOrEqual(h.Height, set.obstacleHeight + 1e-4f, $"level {level} seed {seed}: {h}");
                        if (h.Kind == VisionLayout.Kind.Stairs)
                            Assert.LessOrEqual(h.Height, set.stairStep + 1e-4f, $"level {level} seed {seed}: {h}");
                        if (h.Kind == VisionLayout.Kind.Ramp)
                            Assert.LessOrEqual(h.SlopeDeg * Mathf.Deg2Rad, set.slope + 1e-4f, $"level {level} seed {seed}: {h}");
                        if (h.Kind == VisionLayout.Kind.Ice)
                            Assert.GreaterOrEqual(h.Mu, set.friction.x - 1e-4f, $"level {level} seed {seed}: {h}");
                    }
                    foreach (var e in l.Events)
                    {
                        switch (e.Kind)
                        {
                            case VisionLayout.EventKind.Push:
                                Assert.LessOrEqual(Mathf.Max(Mathf.Abs(e.Vec.x), Mathf.Abs(e.Vec.y)), set.pushAxis + 1e-4f, $"level {level}: {e}");
                                break;
                            case VisionLayout.EventKind.Ball:
                                Assert.LessOrEqual(e.Value * e.Vec.x, set.ballMomentum + 1e-4f, $"level {level}: {e}");
                                break;
                            case VisionLayout.EventKind.Payload:
                                Assert.That(e.Value, Is.InRange(set.payload.x, set.payload.y), $"level {level}: {e}");
                                break;
                            case VisionLayout.EventKind.Friction:
                                Assert.GreaterOrEqual(e.Value, set.friction.x, $"level {level}: {e}");
                                break;
                            case VisionLayout.EventKind.Tug:
                                Assert.LessOrEqual(Mathf.Abs(e.Vec.y), set.dragForce + 1e-4f, $"level {level}: {e}");
                                break;
                        }
                        if (!e.ByTime)
                            Assert.That(e.At, Is.InRange(2f, l.Goal.x - 1f), $"level {level}: {e} must happen on the way");
                    }
                }
            Object.DestroyImmediate(limits);
        }

        [Test]
        public void Each_level_can_be_built_in_the_world_with_its_hazards_in_place()
        {
            world = HeadlessWorld.Create(flatGround: false);
            var level = world.AddLevelGround(new Vector2(60f, 60f));
            var robot = world.AddRobot("v2", Vector3.zero, worldModel: true);
            var manager = world.AddDisturbances(robot, level: level);
            world.Run(0.3f);
            for (var n = 1; n <= VisionLevels.Count; n++)
            {
                var layout = VisionLevels.Make(n, 3);
                layout.Apply(manager, Vector3.zero, Vector3.forward);
                var solid = layout.Hazards.Count(h => h.Kind != VisionLayout.Kind.Ice);
                Assert.AreEqual(solid, level.Features.Count, $"level {n}: boxes and pits placed");
                foreach (var h in layout.Hazards.Where(x => x.Kind == VisionLayout.Kind.Ice))
                    Assert.Less(robot.Zones.MuAt(new Vector3(-h.Centre.y, 0f, h.Centre.x)), 0.2f, $"level {n}: ice at {h}");
            }
        }
    }
}
