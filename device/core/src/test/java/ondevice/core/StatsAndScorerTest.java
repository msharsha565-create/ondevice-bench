package ondevice.core;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class StatsAndScorerTest {

    @Test
    void medianOddAndEven() {
        assertEquals(3.0, Stats.median(new double[]{5, 1, 3}), 1e-9);
        assertEquals(2.5, Stats.median(new double[]{4, 1, 3, 2}), 1e-9);
    }

    @Test
    void p90MatchesPythonIndexing() {
        // n = 50: index round(0.9 * 49) = round(44.1) = 44 -> value 44
        double[] v = new double[50];
        for (int i = 0; i < 50; i++) {
            v[i] = i;
        }
        assertEquals(44.0, Stats.p90(v), 1e-9);
    }

    @Test
    void top1PicksArgmax() {
        assertEquals(1.0, Scorer.top1(new float[]{0.1f, 0.9f, 0.0f}, 1), 1e-9);
        assertEquals(0.0, Scorer.top1(new float[]{0.1f, 0.9f, 0.0f}, 0), 1e-9);
    }

    @Test
    void top1OnEmptyOutputIsZero() {
        assertEquals(0.0, Scorer.top1(new float[0], 0), 1e-9);
    }
}
