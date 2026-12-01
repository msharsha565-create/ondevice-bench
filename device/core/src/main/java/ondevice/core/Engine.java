package ondevice.core;

/** One loaded model. Implementations wrap a specific runtime (ONNX Runtime, LiteRT, ...). */
public interface Engine extends AutoCloseable {
    /** Run one inference; returns the flattened float output at the configured output index. */
    float[] run(float[] input);

    @Override
    void close();
}
