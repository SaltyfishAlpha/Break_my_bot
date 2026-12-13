using System.Collections.Generic;

namespace BMB
{
    /// <summary>
    /// robot_interface.yaml → terrain_risk: the terrain-risk ("vision") model (W6). Python reader:
    /// models/terrain_risk/; Unity-side description: docs/unity_handoff.md §12.
    /// </summary>
    public sealed class TerrainRiskSpec
    {
        public float Resolution { get; set; }
        public int ReceptiveField { get; set; }
        public int[] HorizonsSteps { get; set; }
        public RiskWindowSpec Window { get; set; }
        public SlowdownSpec Slowdown { get; set; }
        public RiskIceSpec Ice { get; set; }

        /// <summary>Output cells are inset by this many cells on each side of the window ((receptive_field − 1) / 2).</summary>
        public int Half => (ReceptiveField - 1) / 2;
        public int OutNx => Window.Nx - 2 * Half;
        public int OutNy => Window.Ny - 2 * Half;

        /// <summary>Centre of output cell (i, j) in the base yaw frame (Isaac axes: x forward, y left).</summary>
        public (float x, float y) CellCentre(int i, int j) =>
            (Window.X0 + Resolution * (i + Half), Window.Y0 + Resolution * (j + Half));
    }

    /// <summary>Egocentric window: point (i, j) is at (x0 + resolution·i, y0 + resolution·j) in the base yaw frame.</summary>
    public sealed class RiskWindowSpec
    {
        public int Nx { get; set; }
        public int Ny { get; set; }
        public float X0 { get; set; }
        public float Y0 { get; set; }
    }

    public sealed class SlowdownSpec
    {
        public float UpdatePeriodS { get; set; }
        public float HoldS { get; set; }
        public CorridorSpec Corridor { get; set; }
        /// <summary>Per policy ("v1", "v2"): "total" or "ice_excess".</summary>
        public Dictionary<string, string> Trigger { get; set; }
        public Dictionary<string, float> Threshold { get; set; }
    }

    public sealed class CorridorSpec
    {
        public float Length { get; set; }
        public float HalfWidth { get; set; }
    }

    public sealed class RiskIceSpec
    {
        public float Friction { get; set; }
    }
}
