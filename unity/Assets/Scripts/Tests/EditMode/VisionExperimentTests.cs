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
    }
}
