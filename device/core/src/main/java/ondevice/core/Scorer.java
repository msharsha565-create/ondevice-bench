package ondevice.core;

/** Per-sample scoring. Keep in step with the Python task's score(). */
public final class Scorer {
    private Scorer() {
    }

    /** 1.0 if argmax(logits) == label, else 0.0 (top-1 accuracy per sample). */
    public static double top1(float[] logits, int label) {
        if (logits.length == 0) {
            return 0.0;
        }
        int best = 0;
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        return best == label ? 1.0 : 0.0;
    }
}
